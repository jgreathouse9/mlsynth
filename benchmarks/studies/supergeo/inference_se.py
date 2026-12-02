"""Variance estimators for PANGEO's design-based contrast under unequal group weights.

The design. K groups; group k's contrast is d_k = tau_k + s_k h_k, where tau_k is the group's effect, h_k half the
difference between its two halves' untreated contrasts, and s_k an independent fair sign (the group's coin). The
weights w_k (positive, summing to one) are fixed before the coins. The estimate is att = sum_k w_k d_k; its mean is
sum_k w_k tau_k and its variance over the coins is sum_k w_k^2 h_k^2 (`true_variance`).

Three estimators of that variance:

- `se2_paired`, PANGEO's matched-pair form today (`effects._randomization_inference`), K / (K - 1) sum_k w_k^2
  (d_k - att)^2. Its expectation (`expected_paired`) is
  K / (K - 1) [sum_k w_k^2 (tau_k - tau_w)^2 + sum_k w_k^2 h_k^2 (1 - 2 w_k) + (sum_k w_k^2)(sum_j w_j^2 h_j^2)],
  tau_w = sum_k w_k tau_k. At equal weights it is at least the variance; with one large weight the middle term
  goes negative and it can fall far below (weights 0.7 / 0.1 / 0.1 / 0.1, tau = 0, h = 1: 0.131 against 0.52).
- `se2_loo`, each contrast centred on the weighted mean of the other groups, m_k = sum_{j != k} w_j d_j / (1 - w_k):
  sum_k w_k^2 (d_k - m_k)^2. Because d_k and m_k are independent, its expectation (`expected_loo`) is the variance
  plus sum_k w_k^2 [Var(m_k) + (tau_k - tau_{-k})^2], at least the variance for any weights.
- `se2_pairs`, the groups taken in pairs along ``order``: sum over pairs (w_a d_a - w_b d_b)^2, plus (w_c d_c)^2 for
  a group left over. Its expectation (`expected_pairs`) is the variance plus sum over pairs (w_a tau_a - w_b
  tau_b)^2 (plus (w_c tau_c)^2), at least the variance. With equal weights and strata of two it is the paired-strata
  estimator of Bai, Huang, Romano, Shaikh and Tabord-Meehan (arXiv 2503.10851v3, eq. (9), Theorem 3.2(a)); the
  weighted form here is ours.

`coverage` measures the coverage of the t(K - 1) interval att +- t sqrt(V) for each, over draws of the coins on
panels of drawn (w, tau, h). `main` runs the grid and writes one line per cell to a log as it goes.
"""
from __future__ import annotations

import logging
import sys
import time

import numpy as np
from scipy.stats import t as _t

ESTIMATORS = ("paired", "loo", "pairs")


def _check(w, d):
    w = np.asarray(w, dtype=float)
    d = np.asarray(d, dtype=float)
    if w.ndim != 1 or w.shape != d.shape[-1:]:
        raise ValueError(f"The weights ({w.shape}) and the contrasts ({d.shape}) must hold one entry per group.")
    if w.size < 2 or np.any(w <= 0) or abs(w.sum() - 1.0) > 1e-9:
        raise ValueError("The weights must be positive, at least two, and sum to one.")
    return w, d


def true_variance(w, h) -> float:
    w, h = np.asarray(w, float), np.asarray(h, float)
    return float(np.sum(w ** 2 * h ** 2))


def effective_groups(w) -> float:
    """1 / sum_k w_k^2: K at equal weights, near 1 when one group carries the estimate."""
    w = np.asarray(w, float)
    return float(1.0 / np.sum(w ** 2))


def se2_paired(w, d):
    w, d = _check(w, d)
    K = w.size
    att = d @ w
    return K / (K - 1) * np.sum(w ** 2 * (d - att[..., None]) ** 2, axis=-1)


def se2_loo(w, d):
    w, d = _check(w, d)
    att = d @ w
    m = (att[..., None] - w * d) / (1.0 - w)
    return np.sum(w ** 2 * (d - m) ** 2, axis=-1)


def _pairs(K, order):
    order = np.asarray(order)
    if order.shape != (K,) or not np.array_equal(np.sort(order), np.arange(K)):
        raise ValueError(f"The order must be a permutation of the {K} groups.")
    return order[:2 * (K // 2)].reshape(-1, 2), (int(order[-1]) if K % 2 else None)


def se2_pairs(w, d, order):
    w, d = _check(w, d)
    pr, odd = _pairs(w.size, order)
    wd = w * d
    v = np.sum((wd[..., pr[:, 0]] - wd[..., pr[:, 1]]) ** 2, axis=-1)
    return v + (wd[..., odd] ** 2 if odd is not None else 0.0)


def expected_paired(w, tau, h) -> float:
    w, tau, h = (np.asarray(x, float) for x in (w, tau, h))
    K = w.size
    tw = float(w @ tau)
    s2 = float(np.sum(w ** 2))
    return K / (K - 1) * float(np.sum(w ** 2 * (tau - tw) ** 2) + np.sum(w ** 2 * h ** 2 * (1 - 2 * w))
                               + s2 * true_variance(w, h))


def expected_loo(w, tau, h) -> float:
    w, tau, h = (np.asarray(x, float) for x in (w, tau, h))
    out = 0.0
    for k in range(w.size):
        o = np.arange(w.size) != k
        wo = w[o] / (1.0 - w[k])
        out += w[k] ** 2 * (h[k] ** 2 + np.sum(wo ** 2 * h[o] ** 2) + (tau[k] - wo @ tau[o]) ** 2)
    return float(out)


def expected_pairs(w, tau, h, order) -> float:
    w, tau, h = (np.asarray(x, float) for x in (w, tau, h))
    pr, odd = _pairs(w.size, order)
    wt = w * tau
    extra = float(np.sum((wt[pr[:, 0]] - wt[pr[:, 1]]) ** 2)) + (wt[odd] ** 2 if odd is not None else 0.0)
    return true_variance(w, h) + extra


def panel(K, wshape, het, rng):
    """Weights, effects and half imbalances for one panel. ``wshape`` None gives equal weights; else the weights are
    Gamma(wshape) draws, normalised (smaller is more unequal). Effects are 1 + het * N(0, 1); imbalances N(0, 4)."""
    w = np.full(K, 1.0 / K) if wshape is None else rng.gamma(wshape, 1.0, K) + 1e-9
    w = w / w.sum()
    return w, 1.0 + het * rng.normal(size=K), 2.0 * rng.normal(size=K)


def coverage(K, wshape, het, *, panels=20, coins=20000, alpha=0.05, seed=0):
    """Per panel, the share of coin draws whose interval att +- t_{K-1} sqrt(V) covers sum w tau, for each
    estimator. ``pairs`` pairs the groups in order of weight (known before the coins)."""
    rng = np.random.default_rng(seed)
    q = float(_t.ppf(1 - alpha / 2, K - 1))
    out = {k: [] for k in ESTIMATORS}
    out["k_eff"] = []
    for _ in range(panels):
        w, tau, h = panel(K, wshape, het, rng)
        s = rng.choice((-1.0, 1.0), size=(coins, K))
        d = tau + s * h
        err = np.abs(d @ w - w @ tau)
        order = np.argsort(w)
        V = {"paired": se2_paired(w, d), "loo": se2_loo(w, d), "pairs": se2_pairs(w, d, order)}
        for k in ESTIMATORS:
            out[k].append(float(np.mean(err <= q * np.sqrt(V[k]))))
        out["k_eff"].append(effective_groups(w))
    return out


def main(argv):
    log_path = argv[1]
    log = logging.getLogger("inference_se")
    log.setLevel(logging.INFO)
    log.propagate = False
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(fh)
    panels, coins, seed = 20, 20000, 20261202
    log.info(f"# panels {panels} per cell, coins {coins} per panel, nominal 0.95, t(K-1), seed {seed}; "
             f"cell: median coverage [Q1, Q3] over panels, then the median effective number of groups")
    for K in (10, 20, 40, 60):
        for wshape in (None, 5.0, 1.0, 0.5):
            for het in (0.0, 1.0):
                t0 = time.perf_counter()
                c = coverage(K, wshape, het, panels=panels, coins=coins, seed=seed + K)
                cells = " | ".join(
                    f"{k} {np.median(c[k]):.3f} [{np.quantile(c[k], .25):.3f}, {np.quantile(c[k], .75):.3f}]"
                    for k in ESTIMATORS)
                log.info(f"K {K:2d} weights {'equal' if wshape is None else wshape:>5} het {het:.0f} | {cells} | "
                         f"k_eff {np.median(c['k_eff']):5.1f} | {time.perf_counter() - t0:.1f} s")
                fh.flush()
    log.info("# done")


if __name__ == "__main__":  # pragma: no cover - the study run
    main(sys.argv)
