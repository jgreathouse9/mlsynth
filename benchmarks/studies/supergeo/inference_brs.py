"""Bai, Romano and Shaikh's adjusted inference for matched pairs: their Table 1 reproduced, and their adjusted
randomization test measured on PANGEO's pairs.

Source: Bai, Romano and Shaikh, "Inference in Experiments with Matched Pairs", cemmap working paper CWP19/19,
version of April 23, 2019 (SOURCES.md, ``bai2019matched``). Equation, theorem and page numbers here are that
version's printed ones.

The setting (section 2, pp. 2-4). 2n units drawn i.i.d., paired on a covariate X into pairs {pi(2j-1), pi(2j)},
j = 1..n, and one unit of each pair treated by a fair coin, independently across pairs (Assumption 2.2). With d_j
pair j's treated outcome minus its control outcome, the pairs in the order pi:

- the estimate is the difference in means, Delta_hat = mean_j d_j (eqs. (5) and (7), pp. 4-5);
- tau2 = mean_j d_j^2 (eq. (21), p. 8) and lambda2 = (2/n) sum_{j <= floor(n/2)} d_{2j-1} d_{2j} (eq. (22)),
  the products of adjacent pairs' contrasts;
- the matched-pairs t-test studentizes by tau2 - Delta_hat^2 (eq. (14), p. 6), the adjusted t-test by
  nu2 = tau2 - (lambda2 + Delta_hat^2) / 2 (eqs. (20) and (24), p. 8);
- a randomization test (eqs. (28)-(29), p. 9) compares a statistic with its values under within-pair swaps of
  treatment, which flip the signs of the d_j: the naive one |sqrt(n) Delta_hat| (Remark 3.11, p. 11), the
  adjusted one |T_adj| (Theorem 3.5, p. 10), each over the identity and B - 1 drawn swaps (Remark 3.8, p. 10).
  A null Delta_0 is tested on the contrasts minus Delta_0 (Remark 3.10, p. 11).

Under Assumption 2.1 (moments, Lipschitz conditional means) and Assumptions 2.2 to 2.4, the adjusted t-test and
the adjusted randomization test have limiting rejection probability alpha under Delta(Q) = Delta_0 (Theorems 3.3
and 3.5). Assumption 2.4 asks that consecutive pairs be close in X; pairing neighbours in sorted order of a
scalar X satisfies it (Theorem 4.1, pp. 11-12). The two-sample t-test, the matched-pairs t-test and the naive
randomization test have limiting size at most alpha, strictly below it unless (12) or (17) holds (Theorems 3.1
and 3.2, Remark 3.11). Every randomization test has size at most alpha in finite samples under the null that
Y(1) | X and Y(0) | X have one distribution (Theorem 3.4, p. 10).

Two identities used below (ours; tested in exact arithmetic). With n even, nu2 is the average of the
matched-pairs variance and the variance from adjacent pairs' differences,

    nu2 = (1/2) mean_j (d_j - Delta_hat)^2 + (1/(2n)) sum_{j <= n/2} (d_{2j-1} - d_{2j})^2,

a sum of squares, so nu2 >= 0, and unchanged by a shift of every d_j. And under PANGEO's design-based model
(inference_se.py: d_k = tau_k + s_k h_k, tau and h fixed, a fair sign s_k per pair, n = K even), the expectation
of nu2 over the signs is mean_k h_k^2 (1 - 1/(2K)) + (1/2) var_k(tau) + (1/(2K)) sum over adjacent pairs of
(tau_a - tau_b)^2, against K times the estimate's variance, mean_k h_k^2: the matched-pairs form carries all of
var_k(tau), nu2 half of it plus the adjacent differences. The adjacent-pairs form alone, (1/K) sum (d_a - d_b)^2,
carries only the adjacent differences; it is the paired-strata estimator of Bai, Huang, Romano, Shaikh and
Tabord-Meehan at strata of two (arXiv 2503.10851v3, eq. (9), Theorem 3.2(a); inference_se.se2_pairs).

Measurements (`main`, one log line per cell, flushed as written):

1. ``table1``: Models 1-6 of section 5 (p. 13) at n = 100, gamma = 1, sigma_1 = 1, 10^4 replications, B = 1000,
   alpha = 0.05; each test's rejection rate under Delta = 0 and Delta = 1/4 beside Table 1's (p. 16).
2. ``small``: the same models at n = 10, 20 and 40 pairs, the sizes of PANGEO's experiments, with the
   adjacent-pairs studentizer as a third randomization statistic.
3. ``design``: PANGEO's design-based setting at equal weights, K = 10, 20, 40 pairs; coverage of the mean effect
   by the inverted randomization tests and the t intervals, and the width of the inverted intervals.
"""
from __future__ import annotations

import itertools
import logging
import math
import sys
import time

import numpy as np
from scipy.stats import norm, t as _t

MODELS = (1, 2, 3, 4, 5, 6)
TESTS = ("t_test", "naive", "mp_t", "t_adj", "r_adj")
FLIP_STATISTICS = ("naive", "adjusted", "adjacent")
SCENARIOS = ("const", "shuffled", "sorted", "lift")
DESIGN_ARMS = ("flip_naive", "flip_adjusted", "flip_adjacent", "t_paired", "z_adjusted", "t_adjusted")

# Table 1 (p. 16): rejection rates in percent at gamma = 1, sigma_1 = 1, n = 100, columns in the order of TESTS.
TABLE1_H0 = {1: (4.25, 5.02, 5.31, 5.29, 4.97), 2: (4.32, 4.93, 5.43, 5.42, 4.93), 3: (3.51, 4.73, 5.04, 5.15, 4.73),
             4: (1.28, 1.13, 1.29, 4.89, 4.27), 5: (5.69, 0.79, 0.90, 5.68, 4.98), 6: (0.87, 0.65, 0.75, 5.33, 4.83)}
TABLE1_H1 = {1: (40.16, 41.87, 43.20, 43.17, 41.44), 2: (39.23, 41.37, 42.52, 42.29, 40.78),
             3: (35.90, 40.09, 41.56, 42.05, 40.67), 4: (5.43, 5.12, 5.51, 15.97, 14.45),
             5: (9.65, 1.94, 2.18, 9.61, 8.60), 6: (4.80, 4.03, 4.70, 19.41, 17.36)}


def pair_statistics(d):
    """(Delta_hat, tau2, lambda2, nu2) of the contrasts ``d`` (shape (..., n)), the pairs in order: eqs. (7),
    (21), (22) and (20)."""
    d = np.asarray(d, dtype=float)
    n = d.shape[-1]
    m = n // 2
    delta = d.mean(axis=-1)
    tau2 = np.mean(d * d, axis=-1)
    lam2 = (2.0 / n) * np.sum(d[..., 0:2 * m:2] * d[..., 1:2 * m:2], axis=-1)
    return delta, tau2, lam2, tau2 - 0.5 * (lam2 + delta * delta)


def adjacent_variance(d):
    """(1/n) sum over adjacent pairs (d_{2j-1} - d_{2j})^2, plus d_n^2 / n for a pair left over at odd n: the
    paired-strata estimator of n Var(Delta_hat) (Bai, Huang et al., eq. (9), at strata of two)."""
    d = np.asarray(d, dtype=float)
    n = d.shape[-1]
    m = n // 2
    v = np.sum((d[..., 0:2 * m:2] - d[..., 1:2 * m:2]) ** 2, axis=-1)
    if n % 2:
        v = v + d[..., -1] ** 2
    return v / n


def all_signs(n):
    """Every sign vector of length n, the identity first: (2^n, n)."""
    return np.array(list(itertools.product((1.0, -1.0), repeat=n)))


def draw_signs(n, B, rng, reps=None):
    """The identity and B - 1 swaps drawn uniformly (Remark 3.8): (B, n), or (reps, B, n) with its own draws per
    replication."""
    shape = (B - 1, n) if reps is None else (reps, B - 1, n)
    s = rng.integers(0, 2, size=shape, dtype=np.int8).astype(float) * 2.0 - 1.0
    ones = np.ones((1, n)) if reps is None else np.ones((reps, 1, n))
    return np.concatenate([ones, s], axis=-2)


def _ratio(m, v):
    se = np.sqrt(np.maximum(v, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(se > 0, m / np.where(se > 0, se, 1.0), np.where(m > 0, np.inf, 0.0))


def flip_statistic(x, stat, signs):
    """The statistic of each row of ``x`` (shape (C, n): contrasts minus Delta_0) under every swap in ``signs``
    ((B, n), or (C, B, n) with one set per row), the identity first: (C, B). ``naive`` is |sqrt(n) Delta_hat|,
    ``adjusted`` |sqrt(n) Delta_hat| / nu, ``adjacent`` |sqrt(n) Delta_hat| over the root of `adjacent_variance`."""
    if stat not in FLIP_STATISTICS:
        raise ValueError(f"Unknown statistic {stat!r}; expected one of {FLIP_STATISTICS}.")
    x = np.asarray(x, dtype=float)
    xs = signs * x[:, None, :]
    n = x.shape[-1]
    delta, _, _, nu2 = pair_statistics(xs)
    m = np.sqrt(n) * np.abs(delta)
    if stat == "naive":
        return m
    return _ratio(m, nu2 if stat == "adjusted" else adjacent_variance(xs))


def critical_value(T, alpha):
    """R_hat^{-1}(1 - alpha) of eq. (29) for each row of ``T`` (shape (C, B)): inf{t : R_hat(t) >= 1 - alpha},
    the ceil(B (1 - alpha))-th smallest of the row's B values."""
    T = np.asarray(T, dtype=float)
    B = T.shape[-1]
    k = min(B, max(1, int(math.ceil(B * (1.0 - alpha) - 1e-9))))
    return np.partition(T, k - 1, axis=-1)[..., k - 1]


def reject(T, alpha):
    """Eq. (28): the observed statistic (column 0, the identity swap) above the critical value."""
    T = np.asarray(T, dtype=float)
    return T[..., 0] > critical_value(T, alpha)


def potential_outcomes(model, x, eps0, eps1, delta, gamma=1.0, sigma1=1.0):
    """Y(0) and Y(1) of Models 1-6 (section 5, p. 13): Y(d) = mu_d + m_d(X) + sigma_d(X) eps_d with mu_0 = 0,
    mu_1 = ``delta`` and X ~ U[0, 1]."""
    x = np.asarray(x, dtype=float)
    q = 10.0 * (x * x - 1.0 / 3.0)
    s0, s1 = np.ones_like(x), np.full_like(x, sigma1)
    if model == 1:
        m0 = m1 = gamma * (x - 0.5)
    elif model == 2:
        m0 = m1 = np.sin(gamma * (x - 0.5))
    elif model == 3:
        m0 = np.sin(gamma * (x - 0.5))
        m1 = m0 + x * x - 1.0 / 3.0
    elif model in (4, 6):
        m0, m1 = np.zeros_like(x), q
        if model == 6:
            s0, s1 = x * x, sigma1 * x * x
    elif model == 5:
        m0, m1 = -q, q
    else:
        raise ValueError(f"Unknown model {model!r}; expected one of {MODELS}.")
    return m0 + s0 * eps0, delta + m1 + s1 * eps1


def draw_pairs(rng, reps, n, model, delta, gamma=1.0, sigma1=1.0):
    """``reps`` draws of 2n units of a model, paired as neighbours in sorted order of X (Theorem 4.1) and one unit
    of each pair treated by a fair coin (Assumption 2.2): the pairs' covariates ``x`` (reps, n, 2) and the treated
    and control outcomes ``yt`` and ``yc`` (reps, n), the pairs in sorted order."""
    x = np.sort(rng.random((reps, 2 * n)), axis=1)
    y0, y1 = potential_outcomes(model, x, rng.normal(size=x.shape), rng.normal(size=x.shape), delta, gamma, sigma1)
    first = rng.random((reps, n)) < 0.5
    y0, y1 = y0.reshape(reps, n, 2), y1.reshape(reps, n, 2)
    yt = np.where(first, y1[..., 0], y1[..., 1])
    yc = np.where(first, y0[..., 1], y0[..., 0])
    return {"x": x.reshape(reps, n, 2), "yt": yt, "yc": yc}


def rejection_rates(model, n, delta, reps, B=1000, alpha=0.05, seed=0, chunk=100, adjacent=False):
    """Each test's rejection rate of Delta(Q) = 0 at level alpha over ``reps`` replications of a model with true
    effect ``delta``: the five of `TESTS`, and with ``adjacent`` the randomization test studentized by
    `adjacent_variance` as ``r_adjacent``."""
    rng = np.random.default_rng(seed)
    z = float(norm.ppf(1 - alpha / 2))
    keys = TESTS + (("r_adjacent",) if adjacent else ())
    hits = dict.fromkeys(keys, 0)
    done = 0
    while done < reps:
        c = min(chunk, reps - done)
        p = draw_pairs(rng, c, n, model, delta)
        yt, yc = p["yt"], p["yc"]
        d = yt - yc
        dhat, tau2, _, nu2 = pair_statistics(d)
        m = np.sqrt(n) * np.abs(dhat)
        hits["t_test"] += int(np.sum(m > z * np.sqrt(yt.var(axis=1) + yc.var(axis=1))))     # eqs. (6), (8)-(9)
        hits["mp_t"] += int(np.sum(m > z * np.sqrt(np.maximum(tau2 - dhat * dhat, 0.0))))   # eqs. (13)-(14)
        hits["t_adj"] += int(np.sum(m > z * np.sqrt(np.maximum(nu2, 0.0))))                 # eqs. (23)-(24)
        signs = draw_signs(n, B, rng, reps=c)
        hits["naive"] += int(np.sum(reject(flip_statistic(d, "naive", signs), alpha)))
        hits["r_adj"] += int(np.sum(reject(flip_statistic(d, "adjusted", signs), alpha)))
        if adjacent:
            hits["r_adjacent"] += int(np.sum(reject(flip_statistic(d, "adjacent", signs), alpha)))
        done += c
    return {k: v / reps for k, v in hits.items()}


def design_panel(K, scenario, rng):
    """Effects ``tau`` and half imbalances ``h`` of K pairs in pair order, for PANGEO's design-based model.
    ``const``: tau = 1, h ~ N(0, 4) (inference_se.py at het 0). ``shuffled``: tau = 1 + N(0, 1) in random order,
    h ~ N(0, 4) (inference_se.py at het 1). ``sorted``: the same effects in increasing order along the pairs, as
    when they follow the index the pairs are sorted on. ``lift``: market sizes x lognormal(0, 1) in increasing
    order, a lift proportional to size, tau = x, and noise proportional to size, h ~ x N(0, 1)."""
    if scenario == "const":
        tau = np.ones(K)
        h = 2.0 * rng.normal(size=K)
    elif scenario in ("shuffled", "sorted"):
        tau = 1.0 + rng.normal(size=K)
        if scenario == "sorted":
            tau = np.sort(tau)
        h = 2.0 * rng.normal(size=K)
    elif scenario == "lift":
        x = np.sort(rng.lognormal(0.0, 1.0, size=K))
        tau, h = x, x * rng.normal(size=K)
    else:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {SCENARIOS}.")
    return tau, h


def flip_pvalues(X, theta, stat, signs, chunk=200):
    """PANGEO's p-value (effects._randomization_inference): the share of swaps, the identity included, whose
    statistic is at least the observed one, for each row of ``X`` (shape (C, K)) at the hypothesis theta."""
    X = np.asarray(X, dtype=float)
    out = []
    for i in range(0, X.shape[0], chunk):
        T = flip_statistic(X[i:i + chunk] - theta, stat, signs)
        obs = T[:, :1]
        tol = 1e-12 * np.maximum(1.0, np.abs(np.where(np.isfinite(obs), obs, 0.0)))
        out.append(np.mean(T >= obs - tol, axis=1))
    return np.concatenate(out)


def interval(d, stat, signs, alpha=0.05, tol=1e-9):
    """The thetas the randomization test of `flip_pvalues` does not reject: (lo, hi), by bracketing outward from
    the estimate and bisecting each end (as inference_signflip.interval)."""
    d = np.asarray(d, dtype=float)
    est = float(d.mean())
    step = float(np.std(d, ddof=1) / np.sqrt(d.size)) or float(np.ptp(d)) or 1.0

    def accepted(theta):
        return flip_pvalues(d[None, :], theta, stat, signs)[0] > alpha

    ends = []
    for sgn in (-1.0, 1.0):
        inside, k = est, 1.0
        while accepted(est + sgn * k * step):
            inside = est + sgn * k * step
            k *= 2.0
        outside = est + sgn * k * step
        while abs(outside - inside) > tol * max(1.0, step):
            mid = 0.5 * (inside + outside)
            inside, outside = (mid, outside) if accepted(mid) else (inside, mid)
        ends.append(inside)
    return ends[0], ends[1]


def design_coverage(K, scenario, *, panels=20, coins=2000, B=1000, alpha=0.05, width_draws=0, seed=0):
    """Per panel of `design_panel`, the share of coin draws that cover the mean effect, for each arm of
    `DESIGN_ARMS`: the randomization tests inverted (``flip_*``; every swap at K <= 10, else the identity and
    B - 1 drawn), PANGEO's matched-pair t(K - 1) interval (``t_paired``), and the adjusted variance with the
    normal (``z_adjusted``, eq. (23)) and the t(K - 1) quantile (``t_adjusted``). With ``width_draws``, also the
    median width of the inverted adjusted and adjacent intervals over the inverted naive one."""
    rng = np.random.default_rng(seed)
    z = float(norm.ppf(1 - alpha / 2))
    q = float(_t.ppf(1 - alpha / 2, K - 1))
    out = {k: [] for k in DESIGN_ARMS + ("width_adjusted", "width_adjacent")}
    for _ in range(panels):
        tau, h = design_panel(K, scenario, rng)
        target = float(tau.mean())
        signs = all_signs(K) if K <= 10 else draw_signs(K, B, rng)
        D = tau + rng.choice((-1.0, 1.0), size=(coins, K)) * h
        for stat in FLIP_STATISTICS:
            out["flip_" + stat].append(float(np.mean(flip_pvalues(D, target, stat, signs) > alpha)))
        dhat, _, _, nu2 = pair_statistics(D)
        err = np.abs(dhat - target)
        out["t_paired"].append(float(np.mean(err <= q * D.std(axis=1, ddof=1) / np.sqrt(K))))
        out["z_adjusted"].append(float(np.mean(err <= z * np.sqrt(np.maximum(nu2, 0.0) / K))))
        out["t_adjusted"].append(float(np.mean(err <= q * np.sqrt(np.maximum(nu2, 0.0) / K))))
        if width_draws:
            ra, rj = [], []
            for d in D[:width_draws]:
                lo, hi = interval(d, "naive", signs, alpha)
                base = hi - lo
                lo, hi = interval(d, "adjusted", signs, alpha)
                ra.append((hi - lo) / base)
                lo, hi = interval(d, "adjacent", signs, alpha)
                rj.append((hi - lo) / base)
            out["width_adjusted"].append(float(np.median(ra)))
            out["width_adjacent"].append(float(np.median(rj)))
    return out


def _logger(path):  # pragma: no cover - the study run
    log = logging.getLogger("inference_brs")
    log.setLevel(logging.INFO)
    log.propagate = False
    fh = logging.FileHandler(path, mode="w")
    fh.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(fh)
    return log, fh


def main(argv):  # pragma: no cover - the study run
    part, log_path = argv[1], argv[2]
    log, fh = _logger(log_path)
    if part == "table1":
        reps, B, seed = 10_000, 1000, 20261207
        log.info(f"# Table 1 (p. 16): n 100, gamma 1, sigma_1 1, reps {reps}, B {B}, alpha 0.05, seed {seed} + "
                 f"model; percent, ours (paper's); MC SE about 0.22 at 5% and 0.5 at 43%")
        for model in MODELS:
            for delta, paper in ((0.0, TABLE1_H0[model]), (0.25, TABLE1_H1[model])):
                t0 = time.perf_counter()
                r = rejection_rates(model, 100, delta, reps, B=B, seed=seed + model)
                cells = " | ".join(f"{k} {100 * r[k]:6.2f} ({p:6.2f})" for k, p in zip(TESTS, paper))
                log.info(f"model {model} delta {delta:.2f} | {cells} | {time.perf_counter() - t0:.0f} s")
                fh.flush()
    elif part == "small":
        reps, B, seed = 10_000, 1000, 20261208
        log.info(f"# Models 1-6 at n pairs 10, 20, 40: gamma 1, sigma_1 1, reps {reps}, B {B}, alpha 0.05, seed "
                 f"{seed} + 100 n + model; percent")
        for n in (10, 20, 40):
            for model in MODELS:
                for delta in (0.0, 0.25):
                    t0 = time.perf_counter()
                    r = rejection_rates(model, n, delta, reps, B=B, seed=seed + 100 * n + model, adjacent=True)
                    cells = " | ".join(f"{k} {100 * v:6.2f}" for k, v in r.items())
                    log.info(f"n {n:3d} model {model} delta {delta:.2f} | {cells} | {time.perf_counter() - t0:.0f} s")
                    fh.flush()
    elif part == "design":
        panels, coins, B, seed = 20, 2000, 1000, 20261209
        log.info(f"# design-based: panels {panels} per cell, coins {coins} per panel, every swap at K 10, else "
                 f"the identity and {B - 1} drawn; nominal 0.95; seed {seed} + K; cell: median coverage [Q1, Q3] "
                 f"over panels; widths: median over panels of the median (20 draws) inverted interval width over "
                 f"the inverted naive one")
        for K in (10, 20, 40):
            for scenario in SCENARIOS:
                t0 = time.perf_counter()
                c = design_coverage(K, scenario, panels=panels, coins=coins, B=B, width_draws=20, seed=seed + K)
                cells = " | ".join(
                    f"{k} {np.median(c[k]):.3f} [{np.quantile(c[k], .25):.3f}, {np.quantile(c[k], .75):.3f}]"
                    for k in DESIGN_ARMS)
                log.info(f"K {K:2d} {scenario:>8} | {cells} | width adjusted {np.median(c['width_adjusted']):.3f} "
                         f"adjacent {np.median(c['width_adjacent']):.3f} | {time.perf_counter() - t0:.0f} s")
                fh.flush()
    else:
        raise SystemExit(f"Unknown part {part!r}; expected table1, small or design.")
    log.info("# done")


if __name__ == "__main__":  # pragma: no cover - the study run
    main(sys.argv)
