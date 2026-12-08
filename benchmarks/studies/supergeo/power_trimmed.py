"""The power of Trimmed Match's reported test, against the normal multiplier of its power analysis.

PANGEO's power analysis states Trimmed Match's minimum detectable return as (z_{1-alpha/2} + z_{power}) times the
estimate's simulated root mean square error (``trimmed_power.simulate_trimmed_power``, ``TrimmedMatchPower.mde_iroas``):
the effect a two-sided z test with that standard error detects with the target power. After the experiment PANGEO
reports Trimmed Match's interval at level 1 - alpha (``effects``, ``trimmed_match=True``): the returns at which the
studentized trimmed mean of the pairs' residuals stays within a threshold, t with K - 2m - 1 degrees of freedom under
Chen and Au's rule (``trim_rule="paper"``, the trim m chosen by the narrowest 50% interval) and the normal under
google/trimmed_match's (``"reference"``, the trim chosen by its standard error). The test of no effect rejects when
zero lies outside that interval. This study measures the multiplier that test needs for the target power, how often
it rejects with no effect, and its power at the normal multiplier's effect, by the number of pairs and the rule, on
Gaussian contrasts and on a real design's held-out windows.

The identity. Trimmed Match is equivariant: the residuals Y_k - t x_k of responses shifted by tau x_k are those of
the unshifted responses at t - tau, so the trim, the estimate and both ends of the interval move by tau
(``trimmed_power``'s module docstring). With every pair's return tau the test therefore rejects when -tau lies
outside the interval of the draw without the effect, and one interval per draw gives the power at every tau, as for
the sign-flip test (``power_flip``): ``power_flip.power_at`` and ``power_flip.required_multiplier``. The multiplier is
the least tau reaching the power over the root mean square of the estimate without the effect, the quantity the power
analysis multiplies by z_{1-alpha/2} + z_{power}.

The closed form (CLAUDE.md invariant 8). With no trim and one spend contrast x for every pair, the interval is the t
interval on the responses, sum_k Y_k / (K x) -+ t_{K-1, 1-alpha/2} s / (x sqrt K), so on independent Gaussian
responses the test holds its level exactly and its power at an effect of delta root mean squares is
P(|T| > t_{K-1, 1-alpha/2}) with T noncentral t on K - 1 degrees of freedom and noncentrality delta. The simulation is
tested against it.

The draws. ``gaussian`` takes independent standard normal responses at equal spend, the coins included (a fair coin
times a symmetric contrast has the contrast's law). ``held_out`` takes a real design's contrasts: every run of X
consecutive held-out periods is one window, the pairs of a random subset enter at equal weights, and each window
takes every coin pattern when there are at most ``coins`` of them, else ``coins`` drawn ones, as in
``trimmed_power``. It draws its subsets and coins from the generator in ``power_flip.held_out``'s order, so with the
same seed both studies measure the same subsets.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.stats import t as _t

from benchmarks.studies.supergeo.power_flip import (
    _tm_residuals,
    normal_multiplier,
    power_at,
    read_log,
    required_multiplier,
    window_contrasts,
)
from mlsynth.utils.pangeo_helpers import effects as ef
from mlsynth.utils.pangeo_helpers.trimmed_match import fit_trimmed_match_batch

_RESULTS = Path(__file__).resolve().parent / "power_trimmed_results"
_RULES = ("paper", "reference")


def trimmed_intervals(Y, x: float, *, alpha: float, rule: str, trim_rate: Optional[float] = None,
                      max_trim_rate: float = 0.25) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trimmed Match at the analysis's level 1 - alpha on every row of ``Y`` (draws by pairs), every pair's spend
    ``x``: ``(estimate, ci_lower, ci_upper, trimmed_per_side)``."""
    b = fit_trimmed_match_batch(Y, x, level=1.0 - alpha, rule=rule, trim_rate=trim_rate,
                                max_trim_rate=max_trim_rate)
    return np.asarray(b.estimate), np.asarray(b.ci_lower), np.asarray(b.ci_upper), np.asarray(b.trimmed_per_side)


def _rms(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _check_pairs(K: int) -> None:
    if K < 2:
        raise ValueError(f"Trimmed Match's test needs at least two pairs; got {K}.")


def gaussian(K: int, alpha: float, power: float, *, R: int, seed: Union[int, Sequence[int]], rule: str,
             trim_rate: Optional[float] = None, max_trim_rate: float = 0.25) -> Dict[str, Any]:
    """On ``R`` draws of ``K`` independent standard normal responses at equal spend: the multiplier Trimmed Match's
    test needs (``mult``), its rejection rate with no effect (``size``), its power at the normal multiplier's effect
    (``power_at_normal``), the estimate's root mean square (``rmse``), the median trim (``m``), the normal multiplier
    and t_{K-2m-1, 1-alpha/2} + t_{K-2m-1, power} at that trim (``t_approx``). ``trim_rate`` fixes the trim rate;
    ``None`` chooses it from the data, by the rule."""
    _check_pairs(K)
    Y = np.random.default_rng(seed).normal(size=(R, K))
    est, lo, hi, m = trimmed_intervals(Y, 1.0 / K, alpha=alpha, rule=rule, trim_rate=trim_rate,
                                       max_trim_rate=max_trim_rate)
    rmse = _rms(est)
    z = normal_multiplier(alpha, power)
    mm = int(np.median(m))
    dof = K - 2 * mm - 1
    return {"K": int(K), "rule": rule, "trim": "data" if trim_rate is None else str(trim_rate),
            "mult": required_multiplier(lo, hi, rmse, power), "normal": z,
            "t_approx": float(_t.ppf(1.0 - alpha / 2.0, dof) + _t.ppf(power, dof)), "m": mm,
            "size": power_at(lo, hi, 0.0), "power_at_normal": power_at(lo, hi, z * rmse), "rmse": rmse,
            "draws": int(R)}


def held_out(D, *, X: int, sizes: Sequence[int], subsets: int, coins: int, alpha: float, power: float, seed: int,
             rule: str, max_trim_rate: float = 0.25) -> List[Dict[str, Any]]:
    """Trimmed Match's test on held-out windows of random subsets of ``sizes`` pairs from the residuals ``D`` (pairs,
    periods), equally weighted (module docstring): per subset, the multiplier it needs, its rejection rate with no
    effect, its power at the normal multiplier's effect, the estimate's root mean square over every window and coin,
    the ratio's (``ratio_rmse``, power_flip's ``se``), the subset's effective number of pairs and the median trim."""
    H = window_contrasts(D, X)
    n_windows, n_pairs = H.shape
    rng = np.random.default_rng(seed)
    z = normal_multiplier(alpha, power)
    rows = []
    for K in sizes:
        _check_pairs(K)
        if K > n_pairs:
            raise ValueError(f"A subset of {K} pairs needs at least that many pairs; the residuals have {n_pairs}.")
        ef._sign_patterns(K, rng=rng)                  # power_flip.held_out's draw, so the subsets are its own
        exact = 2 ** K <= coins
        if exact:
            coin = np.array(np.meshgrid(*[(-1.0, 1.0)] * K, indexing="ij")).reshape(K, -1).T
        else:
            coin = rng.choice((-1.0, 1.0), size=(coins, K))
        for s in range(subsets):
            h = H[:, np.sort(rng.choice(n_pairs, size=K, replace=False))]
            Y = (h[:, None, :] * coin[None, :, :]).reshape(-1, K) / K
            est, lo, hi, m = trimmed_intervals(Y, 1.0 / K, alpha=alpha, rule=rule, max_trim_rate=max_trim_rate)
            rmse = _rms(est)
            a2 = np.mean(h ** 2, axis=0) / K ** 2
            rows.append({"K": int(K), "subset": s, "rule": rule, "windows": int(n_windows), "draws": int(Y.shape[0]),
                         "exact": bool(exact), "rmse": rmse, "ratio_rmse": float(np.sqrt(np.sum(a2))),
                         "k_eff": float(np.sum(a2) ** 2 / np.sum(a2 ** 2)), "m": int(np.median(m)),
                         "mult": required_multiplier(lo, hi, rmse, power), "size": power_at(lo, hi, 0.0),
                         "power_at_normal": power_at(lo, hi, z * rmse)})
    return rows


def held_out_summary(rows: Sequence[Dict[str, Any]], normal: float) -> List[Dict[str, Any]]:
    """By rule and number of pairs, the quartiles over the subsets of the multiplier over the normal one, of the
    rejection rate with no effect and of the power at the normal multiplier's effect."""
    q = (0.25, 0.5, 0.75)
    out = []
    for rule in _RULES:
        for K in sorted({int(r["K"]) for r in rows if r["rule"] == rule}):
            sub = [r for r in rows if r["rule"] == rule and r["K"] == K]
            out.append({"rule": rule, "K": K, "subsets": len(sub),
                        "mult_normal": tuple(np.quantile([r["mult"] / normal for r in sub], q)),
                        "size": tuple(np.quantile([r["size"] for r in sub], q)),
                        "power_at_normal": tuple(np.quantile([r["power_at_normal"] for r in sub], q))})
    return out


def _log(part: str) -> logging.Logger:  # pragma: no cover - the study run
    _RESULTS.mkdir(exist_ok=True)
    log = logging.getLogger(f"power_trimmed.{part}")
    log.setLevel(logging.INFO)
    handler = logging.FileHandler(_RESULTS / f"{part}.log", mode="w")
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    return log


def _row(r: Dict[str, Any], keys: Sequence[str]) -> str:  # pragma: no cover - the study run
    return " ".join(f"{k}={r[k]:.4f}" if isinstance(r[k], float) else f"{k}={r[k]}" for k in keys)


def main(argv: Sequence[str]) -> None:  # pragma: no cover - the study run
    """``python -m benchmarks.studies.supergeo.power_trimmed gaussian|held_out|summary [csv]``: each part writes
    ``power_trimmed_results/<part>.log`` line by line. ``held_out`` reads google/trimmed_match's
    ``example_data_for_design.csv`` (the path given, else the pinned clone), as ``power_flip`` does, and measures
    the subsets ``power_flip``'s ``held_out`` part measured; ``summary`` reads the other two logs."""
    part = argv[0]
    log = _log(part)
    alpha, power = 0.05, 0.80
    log.info(f"# power_trimmed {part}: alpha {alpha}, power {power}, normal multiplier "
             f"{normal_multiplier(alpha, power):.4f}")
    t0 = time.time()
    if part == "gaussian":
        keys = ("K", "rule", "trim", "mult", "normal", "t_approx", "m", "size", "power_at_normal", "rmse", "draws")
        for rule in _RULES:
            for K in (3, 4, 5, 6, 7, 8, 10, 12, 14, 20, 30, 45, 87):
                for trim in (None, 0.0):
                    r = gaussian(K, alpha, power, R=40_000, seed=K, rule=rule, trim_rate=trim)
                    log.info(_row(r, keys) + f" s={time.time() - t0:.0f}")
    elif part == "held_out":
        D = _tm_residuals(argv[1] if len(argv) > 1 else None)
        log.info(f"# {D.shape[0]} pairs, {D.shape[1]} held-out weeks, X = 4")
        keys = ("K", "subset", "rule", "windows", "draws", "exact", "rmse", "ratio_rmse", "k_eff", "m", "mult",
                "size", "power_at_normal")
        plan = [((K,), 40, K) for K in (6, 7, 8, 10, 12, 14, 20, 30, 45)] + [((D.shape[0],), 1, 0)]
        for rule in _RULES:
            for sizes, subsets, seed in plan:
                for r in held_out(D, X=4, sizes=sizes, subsets=subsets, coins=1024, alpha=alpha, power=power,
                                  seed=seed, rule=rule):
                    log.info(_row(r, keys) + f" s={time.time() - t0:.0f}")
    elif part == "summary":
        _summary(log, normal_multiplier(alpha, power))
    else:
        raise SystemExit(f"unknown part {part!r}")
    log.info(f"# done in {time.time() - t0:.0f} s")


def _summary(log: logging.Logger, normal: float) -> None:  # pragma: no cover - the study run
    """The tables of the roadmap's note, from the two logs."""
    def q(v):  # median [quartiles]
        return f"{v[1]:.3f} [{v[0]:.3f}, {v[2]:.3f}]"

    log.info("# A. Gaussian contrasts, equal spend: the multiplier the test needs over the normal one and over "
             "t_{K-2m-1}, and the rejection rate with no effect, the trim chosen from the data and fixed at 0")
    rows = read_log(_RESULTS / "gaussian.log")
    for r in rows:
        if r["trim"] != "data":
            continue
        fixed = next(f for f in rows if (f["K"], f["rule"]) == (r["K"], r["rule"]) and f["trim"] != "data")
        log.info(f"rule={r['rule']} K={r['K']} m={r['m']} mult={r['mult']:.3f} mult/normal={r['mult'] / normal:.3f} "
                 f"mult/t_approx={r['mult'] / r['t_approx']:.3f} size={r['size']:.4f} "
                 f"power_at_normal={r['power_at_normal']:.3f} size_trim0={fixed['size']:.4f} "
                 f"mult_trim0/normal={fixed['mult'] / normal:.3f}")
    log.info("# B. Held-out windows of the Trimmed Match example design, equal weights: median [quartiles] over "
             "the subsets")
    held = read_log(_RESULTS / "held_out.log")
    for r in held_out_summary(held, normal):
        log.info(f"rule={r['rule']} K={r['K']} subsets={r['subsets']} mult/normal={q(r['mult_normal'])} "
                 f"size={q(r['size'])} power_at_normal={q(r['power_at_normal'])}")


if __name__ == "__main__":  # pragma: no cover - the study run
    main(sys.argv[1:])
