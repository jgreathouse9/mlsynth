"""RCA: the inverted sign-flip interval under-covers the weighted average effect at few pairs.

Incident (inference_signflip_small_results/coverage.log). K = 12 pairs, weights in proportion to size, sizes
lognormal(0, 1), the same lift in every pair: median coverage 0.922 at nominal 0.95, 59% of panels below 0.93,
minimum 0.500. A constant effect is covered at 0.950 in every cell. Dividing by a standard error moves the median by
at most 0.01.

Design-based terms (inference_se.py): d_k = tau_k + s_k h_k, target theta = sum_k w_k tau_k, m_k = tau_k - theta,
so sum_k w_k m_k = 0. The test of theta flips the signs of x_k = d_k - theta = m_k + s_k h_k. Its observed
statistic is |sum_k w_k x_k| = |sum_k w_k s_k h_k|: the m_k cancel. Its flipped values are |sum_k g_k w_k (m_k +
s_k h_k)|: the m_k do not. Under the sharp null (m = 0) the two are exchangeable and the test is exact; otherwise the
reference distribution's per-pair spread is (m_k + s_k h_k)^2 where the estimate's is h_k^2.

Quantities (all computed before or without the outcome, except where marked):

- ``variance_ratio``: per coin outcome s, r_s = sum_k w_k^2 (m_k + s_k h_k)^2 / sum_k w_k^2 h_k^2, the flip
  distribution's variance over the estimate's. Its mean over the coins is 1 + rho >= 1.
- ``hetero_ratio``: rho = sum_k w_k^2 m_k^2 / sum_k w_k^2 h_k^2.
- ``contribution_pairs``: (sum_k (w_k h_k)^2)^2 / sum_k (w_k h_k)^4, the effective number of pairs by their share
  of the estimate's variance, where 1 / sum w^2 counts them by weight alone.
- ``toy``: K pairs with h = 1, pair 1 at weight w1 and the rest equal, tau_1 chosen so that m_1 = rho1 and every
  other tau 0: the two dials, dominance and heterogeneity at the dominant pair, set directly.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from benchmarks.studies.supergeo import inference_signflip as isf
from benchmarks.studies.supergeo import inference_signflip_small as sfs


def hetero_ratio(w, tau, h) -> float:
    w, tau, h = (np.asarray(a, float) for a in (w, tau, h))
    m = tau - w @ tau
    return float(np.sum((w * m) ** 2) / np.sum((w * h) ** 2))


def contribution_pairs(w, h) -> float:
    c = (np.asarray(w, float) * np.asarray(h, float)) ** 2
    return float(c.sum() ** 2 / np.sum(c ** 2))


def variance_ratio(w, tau, h, signs) -> np.ndarray:
    w, tau, h = (np.asarray(a, float) for a in (w, tau, h))
    m = tau - w @ tau
    return np.sum((w * (m + signs * h)) ** 2, axis=1) / np.sum((w * h) ** 2)


def rejections(w, tau, h, stat, alpha=0.05, *, block=32) -> np.ndarray:
    """Per coin outcome (rows of isf.all_signs(K)), whether the test rejects theta = sum w tau."""
    w, tau, h = (np.asarray(a, float) for a in (w, tau, h))
    signs = isf.all_signs(w.size)
    D = tau + signs * h
    p = np.concatenate([isf._pvalues(w, D[i:i + block], float(w @ tau), stat, signs)
                        for i in range(0, len(D), block)])
    return p <= alpha


def toy(K, w1, rho1):
    """(w, tau, h): pair 1 at weight w1, the rest equal, h = 1, m_1 = rho1 and tau_k = 0 for k > 1."""
    w = np.full(K, (1.0 - w1) / (K - 1))
    w[0] = w1
    tau = np.zeros(K)
    tau[0] = rho1 / (1.0 - w1)
    return w, tau, np.ones(K)


def main(argv):  # pragma: no cover - the study run
    out = open(argv[1], "w", buffering=1)
    say = out.write
    t0 = time.perf_counter()

    say("# A. The two dials on the toy (K = 8, h = 1): coverage of the mean statistic / t_loo\n")
    say("w1 \\ rho1 | " + " | ".join(f"{r:g}" for r in (0, 0.25, 0.5, 1, 1.5, 2, 3, 6)) + "\n")
    for w1 in (1 / 8, 0.3, 0.5, 0.7, 0.9):
        cells = []
        for r in (0, 0.25, 0.5, 1, 1.5, 2, 3, 6):
            w, tau, h = toy(8, w1, r)
            cells.append(f"{1 - rejections(w, tau, h, 'mean').mean():.3f}/"
                         f"{1 - rejections(w, tau, h, 't_loo').mean():.3f}")
        say(f"{w1:.3f} | contribution pairs {contribution_pairs(*toy(8, w1, 0)[::2]):.1f} | " + " | ".join(cells)
            + "\n")

    say("\n# B-D. The incident's panels: K = 8, sizes lognormal(0, 1), weights in proportion to size, one lift "
        "(the log cell's seed; its median 0.875 is the reproduction check)\n")
    K, sx, wt, pat = 8, 1.0, "size", "lift"
    seed = 20261209 + 1000 * K + 100 * int(10 * sx) + 10 * sfs.WEIGHTS.index(wt) + sfs.PATTERNS.index(pat)
    rng = np.random.default_rng(seed)
    signs = isf.all_signs(K)
    rows, r_all, rej_mean, rej_loo = [], [], [], []
    for _ in range(100):
        w, tau, h, _ = sfs.panel(K, sx, pat, wt, rng)
        rm, rl = rejections(w, tau, h, "mean"), rejections(w, tau, h, "t_loo")
        rows.append((1 - rm.mean(), 1 - rl.mean(), 1 / np.sum(w ** 2), contribution_pairs(w, h),
                     hetero_ratio(w, tau, h)))
        r_all.append(variance_ratio(w, tau, h, signs))
        rej_mean.append(rm)
        rej_loo.append(rl)
    rows = np.array(rows)
    r_all, rej_mean, rej_loo = (np.concatenate(a) for a in (r_all, rej_mean, rej_loo))
    say(f"reproduction: median coverage mean {np.median(rows[:, 0]):.3f}, t_loo {np.median(rows[:, 1]):.3f}\n")

    say("\n# B. Per coin outcome: rejection rate of the mean statistic by the flip variance ratio r_s\n")
    edges = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (r_all >= lo) & (r_all < hi)
        say(f"r_s in [{lo:g}, {hi:g}): coins {sel.mean():.3f} of all, rejection rate "
            f"{rej_mean[sel].mean() if sel.any() else float('nan'):.3f}, "
            f"share of all rejections {rej_mean[sel].sum() / max(rej_mean.sum(), 1):.3f}\n")

    say("\n# C. Per panel: coverage of the mean statistic by contribution pairs and rho (median [n panels])\n")
    kb = [(0, 2), (2, 3), (3, 4), (4, 6), (6, 9)]
    rb = [(0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.0), (1.0, np.inf)]
    say("contribution pairs \\ rho | " + " | ".join(f"[{a:g}, {b:g})" for a, b in rb) + "\n")
    for a, b in kb:
        cells = []
        for c, d in rb:
            sel = (rows[:, 3] >= a) & (rows[:, 3] < b) & (rows[:, 4] >= c) & (rows[:, 4] < d)
            cells.append(f"{np.median(rows[sel, 0]):.3f} [{sel.sum()}]" if sel.any() else "- [0]")
        say(f"[{a:g}, {b:g}) | " + " | ".join(cells) + "\n")
    say(f"correlation of coverage with: weight pairs {np.corrcoef(rows[:, 0], rows[:, 2])[0, 1]:.2f}, "
        f"contribution pairs {np.corrcoef(rows[:, 0], rows[:, 3])[0, 1]:.2f}\n")

    say("\n# D. Studentizing: the coin outcomes the mean and t_loo statistics reject\n")
    both = (rej_mean & rej_loo).sum()
    say(f"rejected by mean {rej_mean.sum()}, by t_loo {rej_loo.sum()}, by both {both}, "
        f"Jaccard {both / max((rej_mean | rej_loo).sum(), 1):.3f}\n")

    say("\n# E. Phase 5f's design (inference_se.panel: Gamma(0.5) weights, tau = 1 + N(0, 1), h = 2 N(0, 1)) and "
        "this study's incident cell: rho and contribution pairs, median [Q1, Q3] over 2,000 panels\n")
    from benchmarks.studies.supergeo import inference_se as ise
    for K in (10, 20):
        rng = np.random.default_rng(7 + K)
        v = np.array([(hetero_ratio(w, t, h), contribution_pairs(w, h))
                      for w, t, h in (ise.panel(K, 0.5, 1.0, rng) for _ in range(2000))])
        say(f"5f K {K} Gamma(0.5) het 1: rho {np.median(v[:, 0]):.2f} [{np.quantile(v[:, 0], .25):.2f}, "
            f"{np.quantile(v[:, 0], .75):.2f}], contribution pairs {np.median(v[:, 1]):.1f}\n")
    for K in (8, 12):
        rng = np.random.default_rng(7 + K)
        v = np.array([(hetero_ratio(w, t, h), contribution_pairs(w, h))
                      for w, t, h, _ in (sfs.panel(K, 1.0, "lift", "size", rng) for _ in range(2000))])
        say(f"incident K {K} size lift: rho {np.median(v[:, 0]):.2f} [{np.quantile(v[:, 0], .25):.2f}, "
            f"{np.quantile(v[:, 0], .75):.2f}], contribution pairs {np.median(v[:, 1]):.1f}\n")
    say(f"# done in {time.perf_counter() - t0:.0f} s\n")


if __name__ == "__main__" and len(sys.argv) == 2:  # pragma: no cover - the study run
    main(sys.argv)


def observed_pairs(w, d) -> np.ndarray:
    """The effective number of contributing pairs from the observed contrasts alone, per row of d:
    (sum_k c_k)^2 / sum_k c_k^2 with c_k = (w_k (d_k - att))^2. A diagnostic PANGEO could report."""
    w, d = np.asarray(w, float), np.atleast_2d(np.asarray(d, float))
    c = (w * (d - (d @ w)[:, None])) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c.sum(1) > 0, c.sum(1) ** 2 / np.sum(c ** 2, axis=1), 1.0)


def diagnostic(argv):  # pragma: no cover - the study run
    """F. Per coin outcome over every panel of K = 6, 8, 10 (100 panels a cell, every weights / sx / pattern of
    the coverage log, the log's seeds): coverage of the mean statistic given the observed contributing pairs."""
    edges = [1, 1.5, 2, 2.5, 3, 4, 6, 11]
    hit = np.zeros(len(edges) - 1)
    tot = np.zeros(len(edges) - 1)
    for K in (6, 8, 10):
        signs = isf.all_signs(K)
        for sx in (0.5, 1.0):
            for wt in sfs.WEIGHTS:
                for pat in sfs.PATTERNS:
                    seed = (20261209 + 1000 * K + 100 * int(10 * sx) + 10 * sfs.WEIGHTS.index(wt)
                            + sfs.PATTERNS.index(pat))
                    rng = np.random.default_rng(seed)
                    for _ in range(100):
                        w, tau, h, _ = sfs.panel(K, sx, pat, wt, rng)
                        cov = ~rejections(w, tau, h, "mean")
                        q = observed_pairs(w, tau + signs * h)
                        b = np.clip(np.searchsorted(edges, q, side="right") - 1, 0, len(edges) - 2)
                        np.add.at(hit, b, cov)
                        np.add.at(tot, b, 1)
    with open(argv[1], "a", buffering=1) as out:
        out.write("\n# F. Coverage of the mean statistic by the observed contributing pairs, every coin of every "
                  "panel at K = 6, 8, 10 (all weights, sx and patterns of the coverage log, the log's seeds)\n")
        for lo, hi, a, n in zip(edges[:-1], edges[1:], hit, tot):
            out.write(f"observed pairs [{lo:g}, {hi:g}): share of coins {n / tot.sum():.3f}, coverage "
                      f"{a / max(n, 1):.3f}\n")
        below = tot[:3].sum()
        out.write(f"below 2.5: share {below / tot.sum():.3f}, coverage {hit[:3].sum() / max(below, 1):.3f}; "
                  f"at 2.5 or more: coverage {hit[3:].sum() / max(tot[3:].sum(), 1):.3f}\n")


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "diagnostic":  # pragma: no cover
    diagnostic(sys.argv)
