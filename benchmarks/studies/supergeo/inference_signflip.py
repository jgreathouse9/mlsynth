"""The sign-flip test of PANGEO's design, studentized or not, and the intervals from inverting it.

The design is inference_se.py's: K groups, contrast d_k = tau_k + s_k h_k with an independent fair sign s_k, weights
w_k fixed before the signs, estimate att = sum_k w_k d_k. For a hypothesised effect theta, the test compares a
statistic of x = d - theta with its values at every sign flip g x (all 2^K, or the identity and B - 1 drawn
uniformly). When every group's effect is theta, x_k = s_k h_k is symmetric about zero group by group, the flips
leave its distribution unchanged, and the test has its nominal size exactly, for any statistic and any weights
(Ritzwoller, Romano and Shaikh, arXiv 2406.09521v2, Theorem 2.1 and section 5.1; with drawn flips, Remark 2.1).
When the effects differ, the hypothesis that the weighted average effect is theta is not one the flips leave
invariant, and size holds only approximately; studentizing the statistic is what helps there (their section 5.2).

Statistics (`STATISTICS`):

- ``mean``: |sum_k w_k x_k|, PANGEO's statistic today (`effects._randomization_inference`).
- ``t_paired``: that over the matched-pair standard error of the flipped contrasts (`inference_se.se2_paired`),
  recomputed at every flip.
- ``t_loo``: the same over the leave-one-out standard error (`inference_se.se2_loo`).

`interval` inverts a test: the thetas it does not reject, found by bracketing outward from the estimate and
bisecting to each end (the accepted set is taken to be an interval; Ritzwoller et al., Remark 9.1, show that it is
for an equally weighted t-statistic). `coverage` measures, per panel, the share of coin draws whose test does not
reject the weighted average effect sum_k w_k tau_k: the coverage of the inverted interval. It also measures the
t(K - 1) intervals of inference_se.py on the same draws, and the median width of the inverted interval over the
leave-one-out t interval on a subsample.
"""
from __future__ import annotations

import itertools
import logging
import sys
import time

import numpy as np
from scipy.stats import t as _t

from benchmarks.studies.supergeo import inference_se as ise

STATISTICS = ("mean", "t_paired", "t_loo")
ARMS = ("flip_mean", "flip_t_paired", "flip_t_loo", "t_paired", "t_loo")


def all_signs(K: int) -> np.ndarray:
    """Every sign vector of length K, the identity (all +1) first."""
    return np.array(list(itertools.product((1.0, -1.0), repeat=K)))


def draw_signs(K: int, B: int, rng) -> np.ndarray:
    """The identity and B uniformly drawn sign vectors: B + 1 rows."""
    return np.vstack([np.ones(K), rng.choice((-1.0, 1.0), size=(B, K))])


def _stat(w, x, stat):
    """The statistic of each row of x (shape (..., K))."""
    m = np.abs(x @ w)
    if stat == "mean":
        return m
    if stat == "t_paired":
        v = ise.se2_paired(w, x)
    elif stat == "t_loo":
        v = ise.se2_loo(w, x)
    else:
        raise ValueError(f"Unknown statistic {stat!r}; expected one of {STATISTICS}.")
    se = np.sqrt(np.maximum(v, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(se > 0, m / np.where(se > 0, se, 1.0), np.where(m > 0, np.inf, 0.0))


def _pvalues(w, X, theta, stat, signs):
    """p-values of the rows of X (shape (C, K)) at theta, against the flips in ``signs``."""
    x = np.asarray(X, float) - theta
    T = _stat(w, signs[None, :, :] * x[:, None, :], stat)            # (C, B)
    obs = _stat(w, x, stat)[:, None]
    tol = 1e-12 * np.maximum(1.0, np.abs(np.where(np.isfinite(obs), obs, 0.0)))
    return np.mean(T >= obs - tol, axis=1)


def pvalue(w, d, theta, stat, signs) -> float:
    """The p-value of the hypothesis that every group's effect is theta, from the flips in ``signs`` (first row the
    identity)."""
    w, d = ise._check(w, d)
    signs = np.asarray(signs, float)
    if signs.ndim != 2 or signs.shape[1] != w.size:
        raise ValueError(f"The signs must be a matrix with one column per group ({w.size}); got {signs.shape}.")
    if stat not in STATISTICS:
        raise ValueError(f"Unknown statistic {stat!r}; expected one of {STATISTICS}.")
    return float(_pvalues(w, d[None, :], theta, stat, signs)[0])


def interval(w, d, stat, signs, alpha=0.05, *, tol=1e-9):
    """The thetas the test does not reject at level alpha: (lo, hi)."""
    w, d = ise._check(w, d)
    att = float(w @ d)
    step = float(np.sqrt(ise.se2_loo(w, d))) or float(np.ptp(d)) or 1.0

    def accepted(theta):
        return pvalue(w, d, theta, stat, signs) > alpha

    ends = []
    for sgn in (-1.0, 1.0):
        inside, k = att, 1.0
        while accepted(att + sgn * k * step):
            inside = att + sgn * k * step
            k *= 2.0
        outside = att + sgn * k * step
        while abs(outside - inside) > tol * max(1.0, step):
            mid = 0.5 * (inside + outside)
            inside, outside = (mid, outside) if accepted(mid) else (inside, mid)
        ends.append(inside)
    return ends[0], ends[1]


def coverage(K, wshape, het, *, panels=20, coins=2000, flips=999, alpha=0.05, width_draws=0, seed=0):
    """Per panel, the share of coin draws that cover the weighted average effect, for each arm in `ARMS`; with
    ``width_draws``, also the median ratio of the inverted t_loo interval's width to the t_loo t interval's.
    ``flips`` None enumerates every flip."""
    rng = np.random.default_rng(seed)
    q = float(_t.ppf(1 - alpha / 2, K - 1))
    out = {k: [] for k in ARMS}
    out["width_ratio"] = []
    for _ in range(panels):
        w, tau, h = ise.panel(K, wshape, het, rng)
        target = float(w @ tau)
        signs = all_signs(K) if flips is None else draw_signs(K, flips, rng)
        S = rng.choice((-1.0, 1.0), size=(coins, K))
        D = tau + S * h
        for stat in STATISTICS:
            p = np.concatenate([_pvalues(w, D[i:i + 100], target, stat, signs) for i in range(0, coins, 100)])
            out["flip_" + stat].append(float(np.mean(p > alpha)))
        err = np.abs(D @ w - target)
        out["t_paired"].append(float(np.mean(err <= q * np.sqrt(ise.se2_paired(w, D)))))
        out["t_loo"].append(float(np.mean(err <= q * np.sqrt(ise.se2_loo(w, D)))))
        if width_draws:
            r = []
            for d in D[:width_draws]:
                lo, hi = interval(w, d, "t_loo", signs, alpha)
                r.append((hi - lo) / (2 * q * float(np.sqrt(ise.se2_loo(w, d)))))
            out["width_ratio"].append(float(np.median(r)))
    return out


def main(argv):  # pragma: no cover - the study run
    log_path = argv[1]
    log = logging.getLogger("inference_signflip")
    log.setLevel(logging.INFO)
    log.propagate = False
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(fh)
    panels, coins, flips, seed = 20, 2000, 999, 20261202
    log.info(f"# panels {panels} per cell, coins {coins} per panel, flips all (K = 10) or the identity and {flips} "
             f"drawn, nominal 0.95, seed {seed}; cell: median coverage [Q1, Q3] over panels per arm; width: median "
             f"over panels of the median width of the inverted t_loo interval over the t_loo t interval "
             f"(20 draws a panel)")
    for K in (10, 20, 40):
        for wshape in (None, 1.0, 0.5):
            for het in (0.0, 1.0):
                t0 = time.perf_counter()
                c = coverage(K, wshape, het, panels=panels, coins=coins, flips=None if K <= 10 else flips,
                             width_draws=20, seed=seed + K)
                cells = " | ".join(
                    f"{k} {np.median(c[k]):.3f} [{np.quantile(c[k], .25):.3f}, {np.quantile(c[k], .75):.3f}]"
                    for k in ARMS)
                log.info(f"K {K:2d} weights {'equal' if wshape is None else wshape:>5} het {het:.0f} | {cells} | "
                         f"width {np.median(c['width_ratio']):.3f} | {time.perf_counter() - t0:.0f} s")
                fh.flush()
    log.info("# done")


if __name__ == "__main__":  # pragma: no cover - the study run
    main(sys.argv)
