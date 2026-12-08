"""Phase 5c: choosing the partitions a design blocks on, by a permutation test (Anand and Talbot).

    python -m benchmarks.studies.supergeo.covsel LOG [SEEDS]

A candidate partition of the markets (a region, or a covariate cut into equal-count bins) earns a block in the design
only if its levels separate an outcome the outcome-only design cannot foresee, beyond what random partitions of the
same sizes do. The test is Anand and Talbot's ("Automatic Selection of Partitioning Variables for Small Multiple
Displays", IEEE Transactions on Visualization and Computer Graphics, the manuscript accepted 1 Aug. 2015;
``anand2015partitioning`` in SOURCES.md): a statistic per level of the partition, a z-score of each level against
its permutation null, and the largest z as the partition's score (p. 4).

* The paths tested. :func:`heldout_paths` gives each market's path over a held-out window that follows the
  estimation window, less its estimation-window level. :func:`neighbour_residuals` takes from that the mean of the
  market's k nearest neighbours in the estimation window (Euclidean distance of the level-removed paths), so what
  remains is what the outcome's own history does not predict: a partition that only restates the history (markets
  on one trend) separates the held-out paths but not their residuals. The paper does not correct for correlation
  between the patterns already in the input display and the partitioning variables, so it can choose a display that
  shows a pattern already visible in the original plot (section 5, p. 7); the residuals are that correction here.
* The statistic. For level l with n_l of the n markets, X_l = ||m_l - m||^2, the squared distance of the level's mean
  path from the mean of all markets; n_l X_l summed over the levels is the between-level sum of squares B.
* The null. Under a random partition of the same sizes, the n_l markets of level l are a simple random sample without
  replacement, so for any d distinct markets the chance that all are in the level is
  n_l (n_l - 1) ... (n_l - d + 1) / (n (n - 1) ... (n - d + 1)). X_l is a quadratic form in the level's inclusion
  indicators, so its mean and variance follow from those chances for d up to 4 (:func:`level_moments`), and z_l =
  (X_l - E X_l) / sd(X_l) is exact. The paper estimates the mean and the standard deviation from the permutations,
  since its statistics (scagnostics) have no closed form; this one has, and the closed form is used (CLAUDE.md
  invariant 8). The tests check both moments against every subset of a small panel, in exact rational arithmetic on
  a panel with a large common level.
* The score and its p-value. The paper bounds the chance of a large |z| by Chebyshev's inequality and ranks by the
  largest |z_l| (p. 4), and calls the bound very conservative (section 5, p. 7). Here each summary is referred to its
  own permutation distribution, p = (1 + #{draws at least the observed}) / (1 + draws), for three summaries: the
  largest z_l (the paper's), the mean z_l (the alternative the paper leaves open, section 5, p. 8), and B.
* One-sided. The paper scores |z_l|, because a cognostic can be informative at either end. Here only separation
  is: a level whose mean path lies nearer the overall mean than random levels' do (z_l < 0) is a balanced level.
  After a partition is chosen, any candidate that merges its levels has X_l = 0 on the residual at every level, so
  |z| would score it as informative and choose it next; z does not.
* Sequential selection. The paper suggests sequences of partitionings, in which a choice "would be conditional on the
  other previously used variables, as in model selection methods" (section 5, p. 7).
  :func:`select` tests every candidate, keeps the one with the least p-value if that p-value is at most alpha over
  the number of candidates still in play (Bonferroni, so the chance of choosing any irrelevant candidate at a step is
  at most alpha), takes the means of the cells of every chosen partition crossed out of the paths, and tests the rest
  on that residual. A candidate that shares labels with a chosen one loses what it shared.
* The design and its measure. :func:`design_pairs` pairs the markets by the least sum of squared distances between
  their level-removed fit-window paths, the trajectory cost of PANGEO's pairs, after first making the fewest pairs
  that join two cells of the blocking partition (a penalty above any matching's cost on every such pair; the blossom
  matcher of :mod:`mlsynth.utils.pangeo_helpers.matching` solves both at once). :func:`heldout_cost` scores a design
  on a window after the fit window: for each pair, d_p is the mean over the window of the pair's gap less the gap's
  fit-window mean, and the cost is the mean of d_p^2. Under the design's fair coins the estimate of the window's mean
  effect is the mean of +-d_p, with variance (mean of d_p^2) / P, so two designs of the same P pairs compare as the
  square of the ratio of their standard errors.
* The check. A partition that separates the held-out outcome need not lower a blocked design's cost: blocks of a
  few markets each leave fewer close matches, and when the outcome's own structure is strong the matches lost cost
  more than the blocks save. :func:`checked_blocks` keeps a selection's blocks only if the design blocked on them,
  fitted on the estimation window, has a lower cost on the held-out window than the outcome-only design fitted on
  the same window. Trimmed Match Design judges its pairs the same way, on an evaluation period that does not overlap
  the period they were formed on, since judging them on the same data overstates their power (Chen, Longfils and
  Remy, arXiv:2105.07060, sections 1 and 4.2; ``chen2021tmd`` in SOURCES.md).

The simulation (:func:`simulate`): Y_it = alpha_i + visible lambda_i f_t + shock g_{c(i), t} + noise eps_it, with f a
random walk shared by every market, lambda_i a market's loading on it, and g_c a random walk per planted level c that
is zero in the estimation window and starts at its end. The candidates are the planted partition; a proxy of it with a
quarter of the markets relabelled at random; the loadings cut into four equal-count bins (visible in the estimation
window, so the outcome-only design already sees them); a random partition of unequal sizes; and a covariate of pure
noise cut into four bins. :func:`run_seed` runs the selections and the seven designs of :data:`ARMS` on one panel:
the outcome alone, blocked on each path's selection (u, r), the same after the check, on the planted partition, and
on every candidate crossed.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from mlsynth.utils.pangeo_helpers.matching import min_weight_matching

N_MARKETS = 48
N_LEVELS = 4
N_EST, N_HELD, N_EVAL = 40, 20, 20
N_FIT = N_EST + N_HELD
K_NEIGHBOURS = 5
SHOCK, VISIBLE, NOISE = 0.3, 1.0, 1.0
PROXY_SHARE = 0.25
ALPHA = 0.05
N_PERM = 999
SUMMARIES = ("max", "mean", "between")
SUMMARY = "max"
CANDIDATES = ("planted", "proxy", "visible", "random", "noise_binned")
ARMS = ("outcome", "selected_u", "selected_r", "checked_u", "checked_r", "oracle", "all")
TIE = 1e-10  # a draw within TIE of the observed summary (relative to 1 for z, to the total sum of squares for B) ties it


def _check_int(value, name, lo, hi=None):
    """An integer (a bool is not one) from lo to hi, or ValueError naming it."""
    ok = isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
    if not ok or value < lo or (hi is not None and value > hi):
        span = f"from {lo} to {hi}" if hi is not None else f"of at least {lo}"
        raise ValueError(f"{name} must be an integer {span}, not {value!r}")
    return int(value)


def _check_paths(V, what="the paths"):
    V = np.asarray(V, dtype=float)
    if V.ndim != 2 or V.shape[0] < 2 or V.shape[1] < 1:
        raise ValueError(f"{what} must be a 2-D array of at least two markets and one period, not of shape {V.shape}")
    if not np.isfinite(V).all():
        raise ValueError(f"{what} must be finite")
    return V


def _codes(labels, n):
    """The labels as integer codes 0..L-1 in sorted order of the distinct labels, and the size of each level."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != n:
        raise ValueError(f"the partition must give one label per market ({n}), not an array of shape {labels.shape}")
    _, codes = np.unique(labels, return_inverse=True)
    codes = codes.ravel()
    sizes = np.bincount(codes)
    return codes, sizes


def _windows(T, n_est, n_held):
    ok = (isinstance(n_est, (int, np.integer)) and isinstance(n_held, (int, np.integer))
          and not isinstance(n_est, (bool, np.bool_)) and not isinstance(n_held, (bool, np.bool_))
          and n_est >= 1 and n_held >= 1 and n_est + n_held <= T)
    if not ok:
        raise ValueError(f"the two windows must be at least one period each and fit in the {T} periods, not "
                         f"{n_est!r} and {n_held!r}")
    return int(n_est), int(n_held)


def _demeaned(Y, n):
    """The first n periods of each path less the path's mean over them."""
    Z = Y[:, :n]
    return Z - Z.mean(axis=1, keepdims=True)


def _sq_dist(Z):
    """Squared Euclidean distances between the rows, from their differences (no Gram expansion)."""
    D = Z[:, None, :] - Z[None, :, :]
    return np.einsum("ijt,ijt->ij", D, D)


def heldout_paths(Y, n_est, n_held):
    """Each market's path over the n_held periods after the first n_est, less its mean over the first n_est."""
    Y = _check_paths(Y, "the panel")
    n_est, n_held = _windows(Y.shape[1], n_est, n_held)
    return Y[:, n_est:n_est + n_held] - Y[:, :n_est].mean(axis=1, keepdims=True)


def neighbour_residuals(Y, n_est, n_held, k):
    """The held-out paths, each less the mean held-out path of its k nearest other markets in the estimation window
    (squared distance of the level-removed paths; ties to the lower index)."""
    U = heldout_paths(Y, n_est, n_held)
    n = len(U)
    k = _check_int(k, "k", 1, n - 1)
    D = _sq_dist(_demeaned(np.asarray(Y, dtype=float), n_est))
    np.fill_diagonal(D, np.inf)
    near = np.argsort(D, axis=1, kind="stable")[:, :k]
    return U - U[near].mean(axis=1)


def level_stats(V, labels):
    """X_l = ||m_l - m||^2 for each level (in sorted order of the distinct labels), and the levels' sizes."""
    V = _check_paths(V)
    codes, sizes = _codes(labels, len(V))
    C = V - V.mean(axis=0)
    M = np.zeros((len(sizes), C.shape[1]))
    np.add.at(M, codes, C)
    M /= sizes[:, None]
    return (M * M).sum(axis=1), sizes


def _falling(a, d):
    out = 1
    for j in range(d):
        out *= a - j
    return out


def _coefficients(n, k):
    """Exact rationals (a, b, c, e) with E||s||^2 = e t1 and Var||s||^2 = a t2 + b t3 + c t1^2 for the sum s of a
    random k-subset of n centred vectors (t1 = sum ||c_i||^2, t2 = sum ||c_i||^4, t3 = sum <c_i, c_j>^2)."""
    p = [Fraction(0)] + [Fraction(_falling(k, d), _falling(n, d)) if d <= k else Fraction(0) for d in range(1, 5)]
    e = p[1] - p[2]
    a = p[1] - 7 * p[2] + 12 * p[3] - 6 * p[4]
    b = 2 * p[2] - 4 * p[3] + 2 * p[4]
    c = p[2] - 2 * p[3] + p[4] - e * e
    return a, b, c, e


def _moments(C, sizes):
    """level_moments on centred paths, with each variance's rounding scale: 64 ulps of the sum of the magnitudes of
    its terms, below which a level's X is taken as the same under every partition."""
    n = len(C)
    sq = np.einsum("it,it->i", C, C)
    t1, t2 = float(sq.sum()), float((sq * sq).sum())
    G = C @ C.T
    t3 = float(np.einsum("ij,ij->", G, G))
    mean, var, flat = [], [], []
    for k in np.asarray(sizes).ravel():
        k = _check_int(k, "a level's size", 1, n)
        a, b, c, e = _coefficients(n, k)
        terms = (float(a) * t2, float(b) * t3, float(c) * t1 * t1)
        mean.append(float(e) * t1 / k ** 2)
        var.append(max(sum(terms), 0.0) / k ** 4)
        flat.append(64 * np.finfo(float).eps * sum(abs(x) for x in terms) / k ** 4)
    return np.array(mean), np.array(var), np.array(flat)


def level_moments(V, sizes):
    """The mean and the variance of X_l under a random partition of the same sizes, for each size in sizes.

    With c_i the centred paths and s the sum of the level's c_i, X_l = ||s||^2 / n_l^2. Every term of E||s||^2 and
    E||s||^4 is a product of inner products <c_i, c_j> over at most four distinct markets, each present with the chance
    given in the module docstring; grouping the terms by which indices coincide (Moebius inversion over the
    partitions of the four positions) and using sum_i c_i = 0 leaves t1 = sum ||c_i||^2, t2 = sum ||c_i||^4 and
    t3 = sum_ij <c_i, c_j>^2. The coefficients are formed in exact rationals, since the mean square and the squared
    mean nearly cancel; the paths are centred first (two passes)."""
    V = _check_paths(V)
    mean, var, _ = _moments(V - V.mean(axis=0), sizes)
    return mean, var


@dataclass(frozen=True)
class LevelTest:
    """One partition tested: z per level (sorted order of the distinct labels), the three summaries, and the p-value
    of each against n_perm random partitions of the same sizes."""

    sizes: np.ndarray
    z: np.ndarray
    max_z: float
    mean_z: float
    between: float
    p_max: float
    p_mean: float
    p_between: float
    n_perm: int


def _standardize(X, mu, var, flat):
    """(X - mu) / sd per level, and 0 for a level whose variance is within its rounding scale."""
    still = var <= flat
    return np.where(still, 0.0, (X - mu) / np.sqrt(np.where(still, 1.0, var)))


def permutation_test(V, labels, n_perm, rng):
    """The partition's z-scores and the permutation p-values of the largest z, the mean z and B."""
    V = _check_paths(V)
    codes, sizes = _codes(labels, len(V))
    if len(sizes) < 2:
        raise ValueError("the partition must have at least two levels")
    n_perm = _check_int(n_perm, "n_perm", 1)
    n, L = len(V), len(sizes)
    C = V - V.mean(axis=0)
    mu, var, flat = _moments(C, sizes)
    rows = np.vstack([codes, rng.permuted(np.tile(codes, (n_perm, 1)), axis=1)])
    onehot = (rows[:, None, :] == np.arange(L)[None, :, None]).astype(float)
    M = (onehot @ C) / sizes[None, :, None]
    X = np.einsum("blt,blt->bl", M, M)
    Z = _standardize(X, mu, var, flat)
    stats = {"max": Z.max(axis=1), "mean": Z.mean(axis=1), "between": X @ sizes}
    scale = {"max": 1.0, "mean": 1.0, "between": float(np.einsum("it,it->", C, C))}
    p = {}
    for name, s in stats.items():
        obs = s[0]
        p[name] = (1 + int(np.count_nonzero(s[1:] >= obs - TIE * max(abs(obs), scale[name])))) / (1 + n_perm)
    return LevelTest(sizes=sizes, z=Z[0], max_z=float(stats["max"][0]), mean_z=float(stats["mean"][0]),
                     between=float(stats["between"][0]), p_max=p["max"], p_mean=p["mean"], p_between=p["between"],
                     n_perm=n_perm)


def equal_count_bins(x, n_bins):
    """Equal-count bins of x: bin j holds the markets of ranks j n / n_bins to (j + 1) n / n_bins (ties to the lower
    index), so the sizes differ by at most one and the bins follow the order of x."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("the covariate must be a finite 1-D array")
    n = len(x)
    if n < 2:
        raise ValueError(f"equal-count bins need at least two markets, not {n}")
    n_bins = _check_int(n_bins, "n_bins", 2, n)
    rank = np.empty(n, dtype=int)
    rank[np.argsort(x, kind="stable")] = np.arange(n)
    return rank * n_bins // n


def cross(*partitions):
    """The cells of the partitions crossed, as integer codes."""
    if not partitions:
        raise ValueError("cross needs at least one partition")
    n = len(partitions[0])
    stacked = np.vstack([_codes(p, n)[0] for p in partitions])
    _, codes = np.unique(stacked, axis=1, return_inverse=True)
    return codes.ravel()


def remove_levels(V, labels):
    """The paths less their level's mean path."""
    V = _check_paths(V)
    codes, sizes = _codes(labels, len(V))
    M = np.zeros((len(sizes), V.shape[1]))
    np.add.at(M, codes, V)
    return V - (M / sizes[:, None])[codes]


_FIELDS = {"max": ("p_max", "max_z"), "mean": ("p_mean", "mean_z"), "between": ("p_between", "between")}


@dataclass(frozen=True)
class Choice:
    name: str
    p: float
    step: int


def select(V, candidates, *, alpha, n_perm, rng, summary=SUMMARY):
    """Choose partitions in turn: at each step the candidate of least p-value on the residual of the paths after the
    partitions already chosen (crossed), if that p-value is at most alpha over the number of candidates left."""
    V = _check_paths(V)
    if not (isinstance(alpha, (float, int)) and not isinstance(alpha, bool) and 0 < alpha < 1):
        raise ValueError(f"alpha must be a number strictly between 0 and 1, not {alpha!r}")
    if summary not in SUMMARIES:
        raise ValueError(f"summary must be one of {SUMMARIES}, not {summary!r}")
    left = dict(candidates)
    chosen, W = [], V
    while left:
        tests = {name: permutation_test(W, labels, n_perm, rng) for name, labels in left.items()}
        p_field, stat_field = _FIELDS[summary]
        score = {name: (getattr(t, p_field), -getattr(t, stat_field)) for name, t in tests.items()}
        best = min(left, key=lambda name: score[name])
        if score[best][0] > alpha / len(left):
            break
        chosen.append(Choice(best, score[best][0], len(chosen)))
        del left[best]
        W = remove_levels(V, cross(*(candidates[c.name] for c in chosen)))
    return chosen


def design_pairs(Y, n_fit, labels=None):
    """The pairing of least squared distance between level-removed fit-window paths, among those with the fewest
    pairs joining two levels of labels (no constraint when labels is None)."""
    Y = _check_paths(Y, "the panel")
    n, T = Y.shape
    if n % 2:
        raise ValueError(f"the design pairs every market, so the count must be even, not {n}")
    n_fit = _check_int(n_fit, "n_fit", 1, T)
    W = _sq_dist(_demeaned(Y, n_fit))
    if labels is not None:
        codes, _ = _codes(labels, n)
        W = W + (1.0 + n * W.max()) * (codes[:, None] != codes[None, :])
    return min_weight_matching(W)["pairs"]


def heldout_cost(Y, pairs, n_fit, n_eval):
    """The mean over pairs of d_p^2, d_p the mean over the n_eval periods after the first n_fit of the pair's gap less
    its mean over the first n_fit."""
    Y = _check_paths(Y, "the panel")
    n_fit, n_eval = _windows(Y.shape[1], n_fit, n_eval)
    pairs = [(int(a), int(b)) for a, b in pairs]
    if not pairs:
        raise ValueError("the design has no pairs")
    a, b = np.array(pairs).T
    gap = Y[a] - Y[b]
    d = gap[:, n_fit:n_fit + n_eval].mean(axis=1) - gap[:, :n_fit].mean(axis=1)
    return float(np.mean(d * d))


def checked_blocks(Y, labels, n_est, n_held):
    """labels, if the design blocked on them and fitted on the first n_est periods has a lower held-out cost over the
    next n_held than the outcome-only design fitted on the same periods; None otherwise, and when labels is None."""
    if labels is None:
        return None
    blocked = heldout_cost(Y, design_pairs(Y, n_est, labels), n_est, n_held)
    plain = heldout_cost(Y, design_pairs(Y, n_est, None), n_est, n_held)
    return labels if blocked < plain else None


def simulate(seed, *, shock=SHOCK, visible=VISIBLE, noise=NOISE):
    """A panel of N_MARKETS markets over N_EST + N_HELD + N_EVAL periods and its candidate partitions (module
    docstring). The draws do not depend on shock, visible or noise, which only scale them."""
    rng = np.random.default_rng(seed)
    n, T = N_MARKETS, N_EST + N_HELD + N_EVAL
    planted = rng.permutation(np.repeat(np.arange(N_LEVELS), n // N_LEVELS))
    proxy = planted.copy()
    move = rng.random(n) < PROXY_SHARE
    proxy[move] = rng.integers(0, N_LEVELS, int(move.sum()))
    lam = rng.normal(size=n)
    covariate = rng.normal(size=n)
    small, mid = n // 8, 3 * n // 8
    random = rng.permutation(np.repeat([0, 1, 2], [small, mid, n - small - mid]))
    alpha = rng.normal(0.0, 10.0, size=n)
    f = rng.normal(size=T).cumsum()
    steps = rng.normal(size=(N_LEVELS, T))
    steps[:, :N_EST] = 0.0
    g = steps.cumsum(axis=1)
    eps = rng.normal(size=(n, T))
    Y = alpha[:, None] + visible * lam[:, None] * f[None, :] + shock * g[planted] + noise * eps
    cand = {"planted": planted, "proxy": proxy, "visible": equal_count_bins(lam, N_LEVELS), "random": random,
            "noise_binned": equal_count_bins(covariate, N_LEVELS)}
    return Y, cand


def run_seed(seed, *, n_perm=N_PERM, shock=SHOCK, visible=VISIBLE, noise=NOISE, alpha=ALPHA):
    """One panel: the first step's p-values and the selections on the held-out paths (u) and on their neighbour
    residuals (r) for each summary, and the held-out cost of each design of ARMS (selections by SUMMARY)."""
    Y, cand = simulate(seed, shock=shock, visible=visible, noise=noise)
    paths = {"u": heldout_paths(Y, N_EST, N_HELD), "r": neighbour_residuals(Y, N_EST, N_HELD, K_NEIGHBOURS)}
    rng = np.random.default_rng([seed, 1])
    first, selected = {}, {}
    for key, V in paths.items():
        tests = {name: permutation_test(V, labels, n_perm, rng) for name, labels in cand.items()}
        first[key] = {name: {s: getattr(t, "p_" + s) for s in SUMMARIES} for name, t in tests.items()}
        selected[key] = {s: [c.name for c in select(V, cand, alpha=alpha, n_perm=n_perm, rng=rng, summary=s)]
                         for s in SUMMARIES}

    def blocks(names):
        return cross(*(cand[name] for name in names)) if names else None

    chosen = {key: blocks(selected[key][SUMMARY]) for key in ("u", "r")}
    checked = {key: checked_blocks(Y, chosen[key], N_EST, N_HELD) for key in ("u", "r")}
    designs = {"outcome": None, "selected_u": chosen["u"], "selected_r": chosen["r"], "checked_u": checked["u"],
               "checked_r": checked["r"], "oracle": cand["planted"], "all": blocks(CANDIDATES)}
    cost, joined = {}, {}
    for arm, labels in designs.items():
        pairs = design_pairs(Y, N_FIT, labels)
        cost[arm] = heldout_cost(Y, pairs, N_FIT, N_EVAL)
        joined[arm] = float(np.mean([cand["planted"][a] != cand["planted"][b] for a, b in pairs]))
    kept = {key: checked[key] is not None for key in ("u", "r")}
    return dict(seed=seed, first=first, selected=selected, cost=cost, joined=joined, kept=kept)


SCENARIOS = {f"shock {shock} visible {visible}": dict(shock=shock, visible=visible)
             for visible in (0.3, 1.0) for shock in (0.0, 0.1, 0.3)}


def summarize(rows):
    """Per scenario: the share of seeds in which each candidate is selected (by path and summary) and in which its
    first-step p-value (by SUMMARY) is at most alpha over the number of candidates; each design's mean held-out cost,
    that mean over the outcome-only design's, the share of seeds in which it costs less than the outcome-only
    design, its mean share of pairs that join two planted levels, and the share of seeds in which the held-out
    check kept each path's blocks."""
    out = {}
    for name in dict.fromkeys(r["scenario"] for r in rows):
        rs = [r for r in rows if r["scenario"] == name]
        cost = {arm: float(np.mean([r["cost"][arm] for r in rs])) for arm in ARMS}
        out[name] = dict(
            seeds=len(rs),
            selected={key: {s: {c: float(np.mean([c in r["selected"][key][s] for r in rs])) for c in CANDIDATES}
                            for s in SUMMARIES} for key in ("u", "r")},
            first={key: {c: float(np.mean([r["first"][key][c][SUMMARY] <= ALPHA / len(CANDIDATES) for r in rs]))
                         for c in CANDIDATES} for key in ("u", "r")},
            cost=cost,
            ratio={arm: cost[arm] / cost["outcome"] for arm in ARMS},
            wins={arm: float(np.mean([r["cost"][arm] < r["cost"]["outcome"] for r in rs])) for arm in ARMS},
            joined={arm: float(np.mean([r["joined"][arm] for r in rs])) for arm in ARMS},
            kept={key: float(np.mean([r["kept"][key] for r in rs])) for key in ("u", "r")},
        )
    return out


def main(argv):  # pragma: no cover - the study run
    log_path = argv[1]
    seeds = int(argv[2]) if len(argv) > 2 else 200
    log = logging.getLogger("covsel")
    log.setLevel(logging.INFO)
    log.propagate = False
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(fh)
    log.info(f"# {N_MARKETS} markets, {N_LEVELS} planted levels, windows {N_EST}/{N_HELD}/{N_EVAL}, k {K_NEIGHBOURS}, "
             f"noise {NOISE}, proxy share {PROXY_SHARE}, alpha {ALPHA}, n_perm {N_PERM}, seeds 0..{seeds - 1}; "
             f"one JSON row per seed, then the summary")
    rows = []
    for name, kw in SCENARIOS.items():
        t0 = time.perf_counter()
        for seed in range(seeds):
            row = dict(scenario=name, **run_seed(seed, **kw))
            rows.append(row)
            log.info(json.dumps(row))
            fh.flush()
        log.info(f"# {name} done in {time.perf_counter() - t0:.0f} s")
    for name, s in summarize(rows).items():
        log.info(f"## {name} ({s['seeds']} seeds)")
        for key in ("u", "r"):
            log.info(f"first step, {key}: " + " ".join(f"{c} {s['first'][key][c]:.3f}" for c in CANDIDATES))
            for summ in SUMMARIES:
                log.info(f"selected, {key}, {summ}: "
                         + " ".join(f"{c} {s['selected'][key][summ][c]:.3f}" for c in CANDIDATES))
        log.info(f"blocks kept by the check: u {s['kept']['u']:.3f}, r {s['kept']['r']:.3f}")
        for arm in ARMS:
            log.info(f"design {arm}: mean cost {s['cost'][arm]:.4f}, over outcome {s['ratio'][arm]:.3f}, "
                     f"below outcome in {s['wins'][arm]:.3f} of seeds, pairs joining planted levels "
                     f"{s['joined'][arm]:.3f}")
    log.info("# done")


if __name__ == "__main__":  # pragma: no cover - the study run
    main(sys.argv)
