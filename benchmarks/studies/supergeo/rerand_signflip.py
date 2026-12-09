"""Rerandomization with a balance check, and what it does to PANGEO's sign-flip test.

Trimmed Match Design draws its assignment again until a balance check on the pre-period passes
(`generate_balanced_random_assignment`, roadmap "Also from Trimmed Match Design"). PANGEO draws one fair coin per
pair and runs its sign-flip test over every flip. This study measures, before anything is built, what drawing again
would buy and what it would cost that test.

Model. Pair k has size x_k ~ lognormal(0, sx) and weight w_k (equal, or x_k / sum x). Its pre-period imbalance is
g_k = noise x_k z_k and its post-period imbalance h_k = noise x_k (rho z_k + sqrt(1 - rho^2) e_k), so rho is how
well the pre-period predicts the post-period. A coin outcome s in {-1, 1}^K gives the contrasts d_k = tau_k + s_k h_k
and the estimate sum_k w_k d_k. The balance check keeps the outcomes whose pre-period imbalance |sum_k w_k s_k g_k|
is among the smallest `share` of all 2^K (`accepted`); the assignment is uniform on the kept set.

Two tests of the hypothesis that every pair's effect is theta, both with the statistic |sum_k w_k f_k (d_k - theta)|:
over every flip f (the test PANGEO reports), and over the flips f = s * s_obs with s in the kept set (the
randomization the assignment actually had). Under a constant effect the second is exact: the observed outcome is
uniform on the kept set, and the flips enumerate the statistic at each kept outcome. Its smallest p-value is
2 / |kept|, since an outcome and its negative give the same statistic, so a small kept set cannot reject at all.

`assess` enumerates the kept outcomes (or a sample of them) and reports the estimate's root mean square error, each
test's coverage of the target, each test's power against zero, and the kept test's p-value floor.
"""
from __future__ import annotations

import logging
import math
import os
import sys
import time

import numpy as np

from benchmarks.studies.supergeo import inference_signflip as isf

MAX_K = 16
METRICS = ("rmse", "cover_all_flips", "cover_accepted_flips", "power_all_flips", "power_accepted_flips",
           "p_floor_accepted", "n_accepted")


def _vectors(*arrays):
    out = [np.asarray(a, float).ravel() for a in arrays]
    if len({a.size for a in out}) != 1:
        raise ValueError(f"The pair arrays must have one length; got {[a.size for a in out]}.")
    return out


def accepted(w, g, share) -> np.ndarray:
    """A mask over `isf.all_signs(K)`: the coin outcomes whose pre-period imbalance |sum w s g| is among the smallest
    ``share`` of the 2^K, ties at the cut kept."""
    w, g = _vectors(w, g)
    K = w.size
    if K > MAX_K:
        raise ValueError(f"K = {K} pairs: the enumeration is for at most {MAX_K} pairs.")
    if not (0.0 < share <= 1.0):
        raise ValueError(f"The accepted share must be in (0, 1]; got {share}.")
    imb = np.abs(isf.all_signs(K) @ (w * g))
    n = int(math.ceil(share * imb.size - 1e-9))
    cut = np.partition(imb, n - 1)[n - 1]
    return imb <= cut + 1e-12 * max(1.0, float(imb.max()))


def _pvalues(w, X, flips):
    """p-values of the rows of X (contrasts less theta) against ``flips``: one flip set, or one per row."""
    obs = np.abs(X @ w)[:, None]
    if flips.ndim == 2:
        T = np.abs((X * w) @ flips.T)
    else:
        T = np.abs(np.einsum("ck,cbk->cb", X * w, flips))
    tol = 1e-12 * np.maximum(1.0, obs)
    return np.mean(T >= obs - tol, axis=1)


def assess(w, tau, h, mask, target, *, alpha, max_coins=None, rng=None) -> dict:
    """The estimate's error and the two tests' coverage of ``target`` and power against 0, over the kept coins."""
    w, tau, h = _vectors(w, tau, h)
    K = w.size
    mask = np.asarray(mask, bool)
    if mask.shape != (2 ** K,) or not mask.any():
        raise ValueError(f"The accepted mask must be a non-empty mask over the 2^{K} coin outcomes.")
    signs = isf.all_signs(K)
    kept = signs[mask]
    coins = kept
    if max_coins is not None and kept.shape[0] > max_coins:
        coins = kept[rng.choice(kept.shape[0], size=max_coins, replace=False)]
    D = tau + coins * h
    est = D @ w
    out = {"rmse": float(np.sqrt(np.mean((est - float(w @ tau)) ** 2)))}
    for name, theta in (("cover", target), ("power", 0.0)):
        X = D - theta
        p_all = _pvalues(w, X, signs)
        p_kept = _pvalues(w, X, kept[None, :, :] * coins[:, None, :])
        if name == "cover":
            out["cover_all_flips"] = float(np.mean(p_all > alpha))
            out["cover_accepted_flips"] = float(np.mean(p_kept > alpha))
        else:
            out["power_all_flips"] = float(np.mean(p_all <= alpha))
            out["power_accepted_flips"] = float(np.mean(p_kept <= alpha))
    out["p_floor_accepted"] = min(1.0, 2.0 / kept.shape[0])
    out["n_accepted"] = float(kept.shape[0])
    return out


def panel(K, sx, rho, weights, pattern, rng, *, noise=0.1, effect=2.5):
    """``(w, g, h, tau, target)`` for one panel. The effect is ``effect`` times the full-randomization standard
    error noise * sqrt(sum w^2 x^2): the same in every pair (``constant``) or in proportion to size (``size``)."""
    x = rng.lognormal(0.0, sx, K)
    w = x / x.sum() if weights == "size" else np.full(K, 1.0 / K)
    z, e = rng.normal(size=K), rng.normal(size=K)
    g = noise * x * z
    h = noise * x * (rho * z + math.sqrt(1.0 - rho ** 2) * e)
    delta = effect * noise * float(np.sqrt(np.sum(w ** 2 * x ** 2)))
    if pattern == "constant":
        tau = np.full(K, delta)
    elif pattern == "size":
        tau = delta * x / float(w @ x)
    else:
        raise ValueError(f"Unknown pattern {pattern!r}; expected 'constant' or 'size'.")
    return w, g, h, tau, float(w @ tau)


SHARES = (1.0, 0.5, 0.2, 0.1, 0.05)


def _cell(args):  # pragma: no cover - the study run
    K, rho, weights, pattern, panels, seed, alpha, max_coins = args
    rng = np.random.default_rng(seed)
    rows = {s: [] for s in SHARES}
    for _ in range(panels):
        w, g, h, tau, target = panel(K, 0.5, rho, weights, pattern, rng)
        for s in SHARES:
            rows[s].append(assess(w, tau, h, accepted(w, g, s), target, alpha=alpha, max_coins=max_coins, rng=rng))
    return {s: {m: float(np.mean([r[m] for r in rows[s]])) for m in METRICS} for s in SHARES}


def main(argv):  # pragma: no cover - the study run
    out = argv[1] if len(argv) > 1 else "rerand_signflip_results"
    os.makedirs(out, exist_ok=True)
    log = logging.getLogger("rerand")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(os.path.join(out, "rerand.log"), mode="w")
    fh.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(fh)
    alpha, panels, max_coins, seed = 0.1, 200, 256, 20261211
    log.info(f"alpha={alpha} panels={panels} max_coins={max_coins} seed={seed} sx=0.5 noise=0.1 effect=2.5 se")
    log.info("K rho weights pattern share | rmse/rmse(1) | cover all / kept | power all / kept | floor | kept")
    i = 0
    for K in (6, 8, 10, 12):
        for rho in (0.0, 0.5, 0.9):
            for weights in ("equal", "size"):
                for pattern in ("constant", "size"):
                    t0 = time.time()
                    res = _cell((K, rho, weights, pattern, panels, seed + i, alpha, max_coins))
                    i += 1
                    base = res[1.0]["rmse"]
                    for s in SHARES:
                        r = res[s]
                        log.info(f"{K:2d} {rho:.1f} {weights:5s} {pattern:8s} {s:4.2f} | {r['rmse'] / base:.3f} | "
                                 f"{r['cover_all_flips']:.3f} / {r['cover_accepted_flips']:.3f} | "
                                 f"{r['power_all_flips']:.3f} / {r['power_accepted_flips']:.3f} | "
                                 f"{r['p_floor_accepted']:.3f} | {r['n_accepted']:.0f}")
                    log.info(f"   ({time.time() - t0:.1f} s)")
                    fh.flush()


if __name__ == "__main__":  # pragma: no cover
    main(sys.argv)
