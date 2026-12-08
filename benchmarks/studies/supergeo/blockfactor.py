"""Phase 5d: blocked designs under a grouped factor model on observed weather.

    python -m benchmarks.studies.supergeo.blockfactor LOG [SEEDS]

The model (PANGEO_ROADMAP.md, phase 5d), for market i in cluster c(i), over days t:

    Y_it = alpha_i + lambda_i' F_t + weather beta_c(i)' W_it + noise eps_it,
    lambda_i = factors (lambda_c(i) + spread nu_i),

with F two random walks shared by every market, lambda_c a cluster's loadings and nu_i a market's departure from them,
W_it market i's observed weather on day t and beta_c the cluster's sensitivities to it. The panel is semi-synthetic:
the weather is real and everything else is drawn. Each market is a city of Lai and Dzombak's 210 (``weather210.py``;
SOURCES.md, ``lai2019cities``), W_it its daily mean temperature and precipitation, each standardized over 2000-2023
(each city's mean removed, one pooled scale per variable), so the seasonal cycle and the daily movement stay. A panel
is one window of N_EST + N_HELD + N_EVAL consecutive days starting on a day drawn from the calendar, the same days for
every market, and a cluster is the cities of one region (the 210 grouped by place into N_REGIONS), so a cluster's
markets share a climate but not their weather: nearby cities' weather moves together, not in step. The factors, the
loadings and their spread, the sensitivities, the levels and the noise are drawn. Without spread, two markets of one
cluster share their loadings and their sensitivities, so F cancels in their difference and the weather leaves
beta_c' (W_a - W_b), the gap between two nearby cities; two markets of different clusters carry
(lambda_c - lambda_c')' F_t and two climates' weather under two sensitivities. Spread moves a cluster's loadings apart,
in proportion to their strength.

The designs (:data:`ARMS`) pair the N_MARKETS markets on the fit window (phase 5c's windows: estimation, held-out,
evaluation, the fit window being the first two):

* sorted: the markets sorted on their fit-window level and paired as neighbours, the closed form for a scalar index
  (:func:`sorted_pairs`), blind to the clusters.
* trajectory: the least sum of squared distances between level-removed fit-window paths, PANGEO's pairs
  (:func:`covsel.design_pairs` without a partition).
* blocked_sorted: the sorted design within each cluster, one closed form per cluster; a cluster of odd count leaves
  one market out, and the markets left out are paired with each other by the trajectory matcher.
* blocked: the trajectory matcher among the pairings with the fewest pairs that join two clusters
  (:func:`covsel.design_pairs` on the planted clusters).
* checked: blocked if phase 5c's held-out check keeps the planted clusters (:func:`covsel.checked_blocks`), trajectory
  otherwise.
* tested: blocked if phase 5c's permutation test on the neighbour residuals separates the planted clusters at ALPHA,
  trajectory otherwise.
* estimated: blocked on clusters estimated from co-movement, k-means on the level-removed estimation-window paths with
  the number of planted clusters given (:func:`kmeans_partition`).

The analyses (:data:`ANALYSES`). ``did`` is phase 5c's held-out cost (:func:`covsel.heldout_cost`): the mean over pairs
of d_p^2, d_p a pair's mean gap over the evaluation window less its mean over the fit window, so two designs of the
same number of pairs compare as the square of the ratio of their standard errors, and of their MDEs. ``weather`` is
the same cost after each pair has the observed weather of both its markets fitted to its gap over the fit window
(:func:`weather_cost`): the weather of the test window is observed and not affected by the treatment, so the analysis
can control for it. Both are reported over the trajectory design's ``did`` cost.

The test. The planted clusters, the k-means clusters and a random partition of the planted sizes, each by phase 5c's
permutation test (largest z) on the held-out paths (u) and on their neighbour residuals (r), at ALPHA.
"""
from __future__ import annotations

import json
import logging
import sys
import time

import numpy as np
from sklearn.cluster import KMeans

from mlsynth.utils.pangeo_helpers.matching import min_weight_matching

from . import covsel, weather210

CLUSTER_SIZES = (11, 11, 9, 9, 8)
N_MARKETS = sum(CLUSTER_SIZES)
N_FACTORS = 2
N_REGIONS = 9
N_VARIABLES = len(weather210.VARIABLES)
MAX_DRAWS = 100
SENSITIVITY_SD = 0.5
LEVEL_SD = 10.0
NOISE = 1.0
N_EST, N_HELD, N_EVAL, N_FIT = covsel.N_EST, covsel.N_HELD, covsel.N_EVAL, covsel.N_FIT
K_NEIGHBOURS = covsel.K_NEIGHBOURS
ALPHA = covsel.ALPHA
N_PERM = covsel.N_PERM
N_INIT = 10
EPS = np.finfo(float).eps
CANDIDATES = ("planted", "estimated", "random")
ARMS = ("sorted", "trajectory", "blocked_sorted", "blocked", "checked", "tested", "estimated")
ANALYSES = ("did", "weather")


def _check_scale(value, name):
    ok = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))
    if not ok or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number of at least 0, not {value!r}")
    return float(value)


def _left_out(x):
    """The position, in the sorted values x of odd count 2s + 1, of the value left out of the cheapest neighbour
    pairing of the rest: one of the even positions 2t, whose pairing costs the gaps (0, 1) .. (2t - 2, 2t - 1) left of
    it and (2t + 1, 2t + 2) .. (2s - 1, 2s) right of it, both prefix sums of the squared neighbour gaps."""
    g = np.diff(x) ** 2
    left = np.concatenate(([0.0], np.cumsum(g[0::2])))
    right = np.concatenate((np.cumsum(g[1::2][::-1])[::-1], [0.0]))
    return 2 * int(np.argmin(left + right))


def sorted_pairs(Y, n_fit, labels=None):
    """Pairs on the fit-window level: the markets sorted on their mean over the first n_fit periods and paired as
    neighbours, within each level of labels when it is given (ties in the order of the markets).

    Neighbours in sorted order are the least sum of squared level gaps over the pairings of an even count, by an
    exchange argument: for levels a <= b <= c <= d, (b - a)^2 + (d - c)^2 <= (c - a)^2 + (d - b)^2 <= (d - a)^2 +
    (c - b)^2, so two crossing or nested pairs never cost less than the two that uncross them, and the one pairing with
    neither is the neighbours'. It holds for any sum over pairs of a convex function of a scalar's gap. With an odd
    count, the market left out is at an even position of the sorted order: leaving out an odd position k pairs k - 1
    with k + 1, which costs at least what leaving out k - 1 and pairing k with k + 1 does. One scan of the even
    positions finds the cheapest (:func:`_left_out`).

    The markets left out, one per level of odd count, are paired with each other by the trajectory cost (squared
    distance between level-removed fit-window paths, the blossom matcher), which has no closed form. The design has
    the fewest pairs that join two levels, half the number of levels of odd count, and checks that before returning.
    """
    Y = covsel._check_paths(Y, "the panel")
    n, T = Y.shape
    if n % 2:
        raise ValueError(f"the design pairs every market, so the count must be even, not {n}")
    n_fit = covsel._check_int(n_fit, "n_fit", 1, T)
    codes = np.zeros(n, dtype=int) if labels is None else covsel._codes(labels, n)[0]
    level = Y[:, :n_fit].mean(axis=1)
    pairs, left = [], []
    for c in range(codes.max() + 1):
        members = np.flatnonzero(codes == c)
        order = members[np.argsort(level[members], kind="stable")]
        if len(order) % 2:
            j = _left_out(level[order])
            left.append(int(order[j]))
            order = np.delete(order, j)
        pairs += [(int(order[i]), int(order[i + 1])) for i in range(0, len(order), 2)]
    if left:
        D = covsel._sq_dist(covsel._demeaned(Y[left], n_fit))
        pairs += [(left[a], left[b]) for a, b in min_weight_matching(D)["pairs"]]
    joined = sum(codes[a] != codes[b] for a, b in pairs)
    if sorted(i for p in pairs for i in p) != list(range(n)) or 2 * joined != len(left):  # pragma: no cover - a
        # perfect matching of the left-out markets joins two levels in each of its pairs; reached only by a defect
        raise RuntimeError("the sorted design is not a pairing of every market with the fewest pairs across levels")
    return pairs


def _check_pairs(pairs, n):
    try:
        pairs = [tuple(p) for p in pairs]
    except TypeError:
        pairs = None
    if pairs == []:
        raise ValueError("the design has no pairs")
    flat = [] if pairs is None else [i for p in pairs for i in p]
    ok = (pairs is not None and all(len(p) == 2 for p in pairs) and len(set(flat)) == len(flat)
          and all(isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_)) and 0 <= i < n
                  for i in flat))
    if not ok:
        raise ValueError(f"the pairs must be disjoint pairs of two distinct markets from 0 to {n - 1}")
    return [(int(a), int(b)) for a, b in pairs]


def weather_cost(Y, W, pairs, n_fit, n_eval):
    """Phase 5c's held-out cost with the weather controlled for. Each pair has its gap fitted over the first n_fit
    periods by least squares on both its markets' weather series and a constant, and d_p is the mean over the next
    n_eval periods of what that fit leaves. W holds one block per market, W[i] its series over the panel's periods
    (series x periods).

    The fit is formed from the gap and the series centred over the fit window (two passes) and solved through the SVD
    by least norm. A direction whose singular value is within the rounding of the centring is taken as absent: each
    centred value is within (n_fit + 2) eps of the series' largest magnitude, so the computed matrix is within
    sqrt(2 V n_fit) times that, in spectral norm, of the exact one (2 V series), and its singular values move by no
    more than that norm. Series that are constant or collinear over the window then fit nothing along those
    directions, whatever their level. Only the first n_fit + n_eval periods are read."""
    Y = covsel._check_paths(Y, "the panel")
    n, T = Y.shape
    n_fit, n_eval = covsel._windows(T, n_fit, n_eval)
    W = np.asarray(W, dtype=float)
    if W.ndim != 3 or W.shape[0] != n or W.shape[1] < 1 or W.shape[2] != T:
        raise ValueError(f"the weather must be a 3-D array of one block per market ({n}), at least one series each, "
                         f"over the panel's {T} periods, not of shape {W.shape}")
    if not np.isfinite(W).all():
        raise ValueError("the weather must be finite")
    pairs = _check_pairs(pairs, n)
    end = n_fit + n_eval

    def did(V):
        return V[..., n_fit:end].mean(axis=-1) - V[..., :n_fit].mean(axis=-1)

    d = np.empty(len(pairs))
    for p, (a, b) in enumerate(pairs):
        g = Y[a, :end] - Y[b, :end]
        X = W[[a, b], :, :end].reshape(-1, end)
        Xc = (X[:, :n_fit] - X[:, :n_fit].mean(axis=1, keepdims=True)).T
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        rounding = np.sqrt(Xc.size) * (n_fit + 2) * EPS * np.abs(X[:, :n_fit]).max()
        keep = s > max(rounding, max(Xc.shape) * EPS * s[0])
        coef = Vt[keep].T @ (U[:, keep].T @ (g[:n_fit] - g[:n_fit].mean()) / s[keep])
        d[p] = did(g) - did(X) @ coef
    return float(np.mean(d * d))


def kmeans_partition(Y, n_est, k, *, seed):
    """Clusters estimated from co-movement: k-means (scikit-learn, k-means++ starts, the best of N_INIT runs from the
    seed) on each market's path over the first n_est periods less its mean over them, the labels numbered in order of
    first appearance. Fewer than k distinct paths are refused, and so are paths that are all flat to the rounding of
    the level removal: a computed mean of n_est values is within (n_est - 1) u of the largest of them (u the unit
    roundoff, recursive summation) and the subtraction adds u more, so (n_est + 2) eps times the largest level bounds
    what a flat path shows."""
    Y = covsel._check_paths(Y, "the panel")
    n, T = Y.shape
    n_est = covsel._check_int(n_est, "n_est", 1, T)
    k = covsel._check_int(k, "k", 2, n)
    seed = covsel._check_int(seed, "seed", 0)
    Z = covsel._demeaned(Y, n_est)
    flat = np.abs(Z).max() <= (n_est + 2) * EPS * np.abs(Y[:, :n_est]).max()
    if flat or len(np.unique(Z, axis=0)) < k:
        raise ValueError(f"k-means into k = {k} clusters needs at least k distinct level-removed paths, not all flat "
                         f"to rounding")
    labels = KMeans(n_clusters=k, n_init=N_INIT, random_state=seed).fit(Z).labels_
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    if len(first) != k:  # pragma: no cover - scikit-learn moves an emptied centre to a far point, so k distinct paths
        # give k clusters
        raise RuntimeError(f"k-means returned {len(first)} clusters, not {k}")
    rank = np.empty(k, dtype=int)
    rank[np.argsort(first)] = np.arange(k)
    return rank[inverse.ravel()]


def _check_source(source, T):
    values = np.asarray(source.values, dtype=float)
    if values.ndim != 3 or values.shape[1] != N_VARIABLES:
        raise ValueError(f"the source's values must have the shape (cities, {N_VARIABLES} variables, days), not "
                         f"{values.shape}")
    if values.shape[2] < T:
        raise ValueError(f"the source must have at least {T} days, not {values.shape[2]}")
    region = np.asarray(source.region)
    if region.shape != values.shape[:1] or not np.issubdtype(region.dtype, np.integer) or region.min() < 0:
        raise ValueError(f"the source must give one region per city ({len(values)}), each a whole number from 0")
    return values, region


def draw_markets(source, rng, T):
    """The panel's markets: a start day drawn uniformly from those that leave T days, the cities whose two variables
    are observed on all of those days, CLUSTER_SIZES regions drawn among those with enough such cities (the clusters
    in order of size, largest first, each given the first region in a random order not yet used that has enough), and
    each cluster's cities drawn from its region without replacement. A start day that leaves some cluster without a
    region is drawn again, up to MAX_DRAWS times. Returns each market's city, each market's cluster (markets in a
    random order) and the start day."""
    values, region = _check_source(source, T)
    D = values.shape[2]
    missing = np.concatenate([np.zeros((len(values), 1)), np.isnan(values).any(axis=1).cumsum(axis=1)], axis=1)
    complete = missing[:, T:] == missing[:, :-T]  # city j complete on the T days from s
    n_regions = int(region.max()) + 1
    for _ in range(MAX_DRAWS):
        start = int(rng.integers(0, D - T + 1))
        count = np.bincount(region[complete[:, start]], minlength=n_regions)
        order = rng.permutation(n_regions)
        chosen = {}
        for c in np.argsort([-size for size in CLUSTER_SIZES], kind="stable"):
            free = [r for r in order if r not in chosen.values() and count[r] >= CLUSTER_SIZES[c]]
            if not free:
                break
            chosen[int(c)] = int(free[0])
        if len(chosen) == len(CLUSTER_SIZES):
            break
    else:
        raise ValueError(f"no window of {T} days in {MAX_DRAWS} draws has enough cities observed on every day in "
                         f"{len(CLUSTER_SIZES)} regions for clusters of {CLUSTER_SIZES}")
    clusters = rng.permutation(np.repeat(np.arange(len(CLUSTER_SIZES)), CLUSTER_SIZES))
    cities = np.empty(len(clusters), dtype=int)
    for c, size in enumerate(CLUSTER_SIZES):
        pool = np.flatnonzero(complete[:, start] & (region == chosen[c]))
        cities[clusters == c] = rng.choice(pool, size=size, replace=False)
    return cities, clusters, start


def simulate(seed, *, source, factors, weather, spread, noise=NOISE):
    """A panel of N_MARKETS markets over N_EST + N_HELD + N_EVAL days from the module's model: each market's weather a
    window of its city's observed weather from source (standardized values, cities x variables x days, NaN where
    missing, and each city's region; :func:`draw_markets`), its planted clusters (sizes CLUSTER_SIZES, one region
    each), the markets' weather W (markets x variables x days), and a random partition of the same sizes. The draws
    do not depend on factors, weather, spread or noise, which only scale them."""
    seed = covsel._check_int(seed, "seed", 0)
    factors, weather, spread, noise = (_check_scale(v, name) for v, name in
                                       ((factors, "factors"), (weather, "weather"), (spread, "spread"),
                                        (noise, "noise")))
    rng = np.random.default_rng(seed)
    n, T, C = N_MARKETS, N_EST + N_HELD + N_EVAL, len(CLUSTER_SIZES)
    cities, clusters, start = draw_markets(source, rng, T)
    W = np.asarray(source.values, dtype=float)[cities, :, start:start + T]
    centre = rng.normal(size=(C, N_FACTORS))
    own = rng.normal(size=(n, N_FACTORS))
    F = rng.normal(size=(T, N_FACTORS)).cumsum(axis=0)
    beta = 1.0 + SENSITIVITY_SD * rng.normal(size=(C, N_VARIABLES))
    alpha = rng.normal(0.0, LEVEL_SD, size=n)
    eps = rng.normal(size=(n, T))
    random = rng.permutation(clusters)
    lam = factors * (centre[clusters] + spread * own)
    Y = alpha[:, None] + lam @ F.T + weather * np.einsum("iv,ivt->it", beta[clusters], W) + noise * eps
    return Y, clusters, W, random


def run_seed(seed, *, source, factors, weather, spread, noise=NOISE, n_perm=N_PERM):
    """One panel: each candidate's p-value (largest z) and test at ALPHA on the held-out paths (u) and their neighbour
    residuals (r), whether the held-out check and the test keep the planted clusters, and for each design of ARMS its
    cost under each analysis of ANALYSES and its share of pairs that join two planted clusters."""
    Y, clusters, W, random = simulate(seed, source=source, factors=factors, weather=weather, spread=spread,
                                      noise=noise)
    estimated = kmeans_partition(Y, N_EST, len(CLUSTER_SIZES), seed=seed)
    candidates = {"planted": clusters, "estimated": estimated, "random": random}
    paths = {"u": covsel.heldout_paths(Y, N_EST, N_HELD),
             "r": covsel.neighbour_residuals(Y, N_EST, N_HELD, K_NEIGHBOURS)}
    rng = np.random.default_rng([seed, 1])
    p = {key: {name: float(covsel.permutation_test(V, labels, n_perm, rng).p_max)
               for name, labels in candidates.items()} for key, V in paths.items()}
    test = {key: {name: p[key][name] <= ALPHA for name in CANDIDATES} for key in paths}
    kept = covsel.checked_blocks(Y, clusters, N_EST, N_HELD) is not None
    tested = test["r"]["planted"]
    designs = {"sorted": sorted_pairs(Y, N_FIT), "trajectory": covsel.design_pairs(Y, N_FIT),
               "blocked_sorted": sorted_pairs(Y, N_FIT, clusters), "blocked": covsel.design_pairs(Y, N_FIT, clusters)}
    designs["checked"] = designs["blocked" if kept else "trajectory"]
    designs["tested"] = designs["blocked" if tested else "trajectory"]
    designs["estimated"] = covsel.design_pairs(Y, N_FIT, estimated)
    cost = {arm: {"did": covsel.heldout_cost(Y, designs[arm], N_FIT, N_EVAL),
                  "weather": weather_cost(Y, W, designs[arm], N_FIT, N_EVAL)} for arm in ARMS}
    cross = {arm: float(np.mean([clusters[a] != clusters[b] for a, b in designs[arm]])) for arm in ARMS}
    return dict(seed=seed, p=p, test=test, kept=kept, tested=tested, cost=cost, cross=cross)


SCENARIOS = {f"factors {f} weather {w} spread {s}": dict(factors=f, weather=w, spread=s)
             for f, w, s in ((0.1, 0.1, 0.0), (0.1, 0.1, 0.5), (0.3, 0.3, 0.0), (0.3, 0.3, 0.5), (1.0, 1.0, 0.0),
                             (1.0, 1.0, 0.5), (0.1, 1.0, 0.0))}


def summarize(rows):
    """Per scenario: each design's mean cost under each analysis, that mean over the trajectory design's mean ``did``
    cost (a ratio of means), the share of seeds in which it costs less than the trajectory design under the same
    analysis, its mean share of pairs that join two planted clusters, each candidate's rate of rejection by the test
    on each path, and the shares of seeds in which the check and the test keep the planted clusters."""
    out = {}
    for name in dict.fromkeys(r["scenario"] for r in rows):
        rs = [r for r in rows if r["scenario"] == name]
        cost = {arm: {a: float(np.mean([r["cost"][arm][a] for r in rs])) for a in ANALYSES} for arm in ARMS}
        base = cost["trajectory"]["did"]
        out[name] = dict(
            seeds=len(rs),
            cost=cost,
            ratio={arm: {a: cost[arm][a] / base for a in ANALYSES} for arm in ARMS},
            wins={arm: {a: float(np.mean([r["cost"][arm][a] < r["cost"]["trajectory"][a] for r in rs]))
                        for a in ANALYSES} for arm in ARMS},
            cross={arm: float(np.mean([r["cross"][arm] for r in rs])) for arm in ARMS},
            test={key: {c: float(np.mean([r["test"][key][c] for r in rs])) for c in CANDIDATES} for key in ("u", "r")},
            kept=float(np.mean([r["kept"] for r in rs])),
            tested=float(np.mean([r["tested"] for r in rs])),
        )
    return out


def main(argv):  # pragma: no cover - the study run
    log_path = argv[1]
    seeds = int(argv[2]) if len(argv) > 2 else 200
    log = logging.getLogger("blockfactor")
    log.setLevel(logging.INFO)
    log.propagate = False
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(fh)
    source = weather210.source(weather210.fetch(), N_REGIONS)
    log.info(f"# {N_MARKETS} markets in clusters of {CLUSTER_SIZES} from {N_REGIONS} regions of "
             f"{len(source.ids)} cities, weather {weather210.VARIABLES} observed daily "
             f"{source.dates[0].date()}..{source.dates[-1].date()} (doi:{weather210.manifest()['doi']}), "
             f"{N_FACTORS} random-walk factors, sensitivity sd {SENSITIVITY_SD}, level sd {LEVEL_SD}, noise {NOISE}, windows "
             f"{N_EST}/{N_HELD}/{N_EVAL}, k {K_NEIGHBOURS}, alpha {ALPHA}, n_perm {N_PERM}, k-means n_init {N_INIT}, "
             f"seeds 0..{seeds - 1}; one JSON row per seed, then the summary")
    rows = []
    for name, kw in SCENARIOS.items():
        t0 = time.perf_counter()
        for seed in range(seeds):
            row = dict(scenario=name, **run_seed(seed, source=source, **kw))
            rows.append(row)
            log.info(json.dumps(row))
            fh.flush()
        log.info(f"# {name} done in {time.perf_counter() - t0:.0f} s")
    for name, s in summarize(rows).items():
        log.info(f"## {name} ({s['seeds']} seeds)")
        for key in ("u", "r"):
            log.info(f"test at {ALPHA}, {key}: " + " ".join(f"{c} {s['test'][key][c]:.3f}" for c in CANDIDATES))
        log.info(f"planted clusters kept by the check {s['kept']:.3f}, by the test {s['tested']:.3f}")
        for arm in ARMS:
            log.info(f"design {arm}: over trajectory {s['ratio'][arm]['did']:.3f}, with the weather control "
                     f"{s['ratio'][arm]['weather']:.3f}; below trajectory in {s['wins'][arm]['did']:.3f} of seeds, "
                     f"{s['wins'][arm]['weather']:.3f} with the control; pairs joining clusters "
                     f"{s['cross'][arm]:.3f}")
    log.info("# done")


if __name__ == "__main__":  # pragma: no cover - the study run
    main(sys.argv)
