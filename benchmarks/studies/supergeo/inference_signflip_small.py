"""The inverted sign-flip interval at few pairs, with effects and imbalances in proportion to market size.

Phase 5f item 2 (inference_signflip.py) measured the interval's coverage at K = 10, 20 and 40 groups with effects
1 + N(0, 1), unrelated to the weights. Phase 5b (inference_brs.py, design.log) found the one cell below nominal:
K = 10, equal weights, effect and imbalance both in proportion to size (median 0.942, lower quartile 0.915). This
study fills the cells neither covered: K = 6 to 12, weights equal or in proportion to the pair's size, and lifts
that are skewed, tied to size, or both.

Design. Pair k has size x_k ~ lognormal(0, sx), fixed before the coins, as are the weights: equal, or x_k / sum x
(the pair's total, as `effects._pair_records` weights a pair). The contrast is d_k = tau_k + s_k h_k with a fair
sign s_k, an imbalance h_k = noise * x_k * N(0, 1), and an effect tau_k = x_k * L_k from a lift L_k (`PATTERNS`):

- ``constant``: tau_k = LIFT for every pair, the sharp null in levels, where the test is exact.
- ``lift``: L_k = LIFT, the same lift everywhere, so the effect in levels varies with size.
- ``lift_skew``: L_k = LIFT * exp(Z_k - 1/2), Z_k ~ N(0, 1), skewed and unrelated to size.
- ``lift_size``: L_k = LIFT * x_k / g, g the geometric mean of x: the largest pairs carry the largest lifts.
- ``lift_skew_size``: the two together.

`exact_coverage` enumerates every coin outcome and every flip (K <= 16), so a panel's coverage carries no Monte
Carlo error: it is the share of the 2^K coin outcomes whose test (inference_signflip._pvalues) does not reject the
weighted average effect sum_k w_k tau_k.
"""
from __future__ import annotations

import logging
import os
import sys
import time

import numpy as np

from benchmarks.studies.supergeo import inference_signflip as isf

PATTERNS = ("constant", "lift", "lift_skew", "lift_size", "lift_skew_size")
WEIGHTS = ("equal", "size")
LIFT = 0.05
MAX_K = 16


def panel(K, sx, pattern, weights, rng, *, noise=0.1):
    """Weights, effects, imbalances and sizes ``(w, tau, h, x)`` for one panel of K pairs."""
    if pattern not in PATTERNS:
        raise ValueError(f"Unknown pattern {pattern!r}; expected one of {PATTERNS}.")
    if weights not in WEIGHTS:
        raise ValueError(f"Unknown weights {weights!r}; expected one of {WEIGHTS}.")
    x = rng.lognormal(0.0, sx, K)
    w = x / x.sum() if weights == "size" else np.full(K, 1.0 / K)
    z = rng.normal(size=K)
    g = float(np.exp(np.mean(np.log(x))))
    lift = {
        "constant": None,
        "lift": np.full(K, LIFT),
        "lift_skew": LIFT * np.exp(z - 0.5),
        "lift_size": LIFT * x / g,
        "lift_skew_size": LIFT * np.exp(z - 0.5) * x / g,
    }[pattern]
    tau = np.full(K, LIFT) if lift is None else x * lift
    h = noise * x * rng.normal(size=K)
    return w, tau, h, x


def exact_coverage(w, tau, h, stat, alpha, *, block=32) -> float:
    """The share of all 2^K coin outcomes whose sign-flip test, over all 2^K flips, does not reject sum w tau."""
    w, tau, h = (np.asarray(a, float) for a in (w, tau, h))
    K = w.size
    if K > MAX_K:
        raise ValueError(f"K = {K} pairs: exact enumeration is for K <= {MAX_K}.")
    if stat not in isf.STATISTICS:
        raise ValueError(f"Unknown statistic {stat!r}; expected one of {isf.STATISTICS}.")
    signs = isf.all_signs(K)
    target = float(w @ tau)
    D = tau + signs * h
    p = np.concatenate([isf._pvalues(w, D[i:i + block], target, stat, signs) for i in range(0, len(D), block)])
    return float(np.mean(p > alpha))


def lift_coverage(w, x, L, ea, eb, stat, alpha, *, block=32) -> float:
    """The share of all 2^K coin outcomes whose lift test (`effects.LiftInference`) does not reject the
    size-weighted lift sum_k w_k x_k L_k / sum_k w_k x_k.

    Pair k's halves have equal pre-period levels and untreated post levels Y_A = x (1 + ea), Y_B = x (1 + eb).
    Half A is treated on s_k = +1. The treated half's post level is (1 + L_k) Y_T, its counterfactual
    c_k = Y_C, and the contrast d_k = (1 + L_k) Y_T - Y_C; the test flips the signs of d_k - theta c_k. With
    L_k = theta for every k that is (1 + theta)(Y_T - Y_C), which the coin negates: the test is exact."""
    w, x, L, ea, eb = (np.asarray(a, float) for a in (w, x, L, ea, eb))
    K = w.size
    if K > MAX_K:
        raise ValueError(f"K = {K} pairs: exact enumeration is for K <= {MAX_K}.")
    signs = isf.all_signs(K)
    target = float(w @ (x * L) / (w @ x))
    YA, YB = x * (1 + ea), x * (1 + eb)
    YT, YC = np.where(signs > 0, YA, YB), np.where(signs > 0, YB, YA)
    X = (1 + L) * YT - YC - target * YC
    p = np.concatenate([isf._pvalues(w, X[i:i + block], 0.0, stat, signs) for i in range(0, len(X), block)])
    return float(np.mean(p > alpha))


def _cell(args):  # pragma: no cover - the study run
    K, sx, weights, pattern, panels, seed = args
    rng = np.random.default_rng(seed)
    cov = {s: [] for s in isf.STATISTICS}
    keff = []
    for _ in range(panels):
        w, tau, h, _ = panel(K, sx, pattern, weights, rng)
        for s in isf.STATISTICS:
            cov[s].append(exact_coverage(w, tau, h, s, 0.05))
        keff.append(1.0 / float(np.sum(w ** 2)))
    return args, cov, keff


def _lift_cell(args):  # pragma: no cover - the study run
    K, sx, weights, pattern, panels, seed = args
    rng = np.random.default_rng(seed)
    cov = {s: [] for s in isf.STATISTICS}
    keff = []
    for _ in range(panels):
        w, tau, _, x = panel(K, sx, pattern, weights, rng)
        ea, eb = 0.1 * rng.normal(size=K), 0.1 * rng.normal(size=K)
        for s in isf.STATISTICS:
            cov[s].append(lift_coverage(w, x, tau / x, ea, eb, s, 0.05))
        keff.append(1.0 / float(np.sum(w ** 2)))
    return args, cov, keff


def main(argv):  # pragma: no cover - the study run
    from multiprocessing import Pool
    log_path, panels = argv[1], int(argv[2]) if len(argv) > 2 else 200
    lift = len(argv) > 3 and argv[3] == "lift"
    seed = 20261209 + (500 if lift else 0)
    cells = [(K, sx, wt, pat, panels, seed + 1000 * K + 100 * int(10 * sx) + 10 * WEIGHTS.index(wt)
              + PATTERNS.index(pat))
             for K in (6, 8, 10, 12) for sx in (0.5, 1.0) for wt in WEIGHTS for pat in PATTERNS
             if not (lift and pat == "constant")]
    with open(log_path, "w", buffering=1) as f:
        f.write(f"# {'lift test, target sum w x L / sum w x; ' if lift else ''}"
                f"{panels} panels a cell, every coin outcome and every flip, nominal 0.95, lift {LIFT}, noise 0.1, "
                f"seed {seed} + cell; per statistic: median coverage [Q1, min], share of panels below 0.93; "
                f"keff: median effective pairs 1 / sum w^2\n")
        t0 = time.perf_counter()
        with Pool(int(os.environ.get("STUDY_PROCS", "4"))) as pool:
            for (K, sx, wt, pat, _, _), cov, keff in pool.imap(_lift_cell if lift else _cell, cells):
                parts = " | ".join(
                    f"{s} {np.median(c):.3f} [{np.quantile(c, .25):.3f}, {np.min(c):.3f}] "
                    f"{np.mean(np.array(c) < 0.93):.2f}" for s, c in cov.items())
                f.write(f"K {K:2d} sx {sx:.1f} weights {wt:5} {pat:14} | {parts} | keff {np.median(keff):.1f} | "
                        f"{time.perf_counter() - t0:.0f} s\n")
        f.write("# done\n")


if __name__ == "__main__":  # pragma: no cover - the study run
    main(sys.argv)
