"""The power of PANGEO's sign-flip test with few pairs, against the normal multiplier of its power analysis.

PANGEO's power analysis (``mlsynth/utils/pangeo_helpers/power.py``) states the minimum detectable effect as
(z_{1-alpha/2} + z_{power}) times the estimate's standard error: the effect a two-sided z test with a known variance
detects with the target power. After the experiment PANGEO reports two other tests (``effects._randomization_inference``):
the sign-flip test of no effect, ``p_permutation``, with the interval from inverting it, ``ci_lower_inverted`` and
``ci_upper_inverted``; and the t(K - 1) interval on the leave-one-out variance, ``ci_lower`` and ``ci_upper``. This
study measures the multiplier each of those two needs for the target power, by the number of pairs, by the weights'
spread, and on a real design's held-out windows.

The design. K pairs with normalised weights w_k fixed before the coins. Pair k's contrast is d_k = tau + x_k, with
x_k = s_k h_k its contrast without the effect: h_k the difference of its halves' untreated contrasts and s_k its fair
coin. The sign-flip test of no effect rejects at alpha when 0 lies outside the inverted interval CI(d)
(``effects._inverted_interval``), and CI(tau + x) = tau + CI(x), because the test of theta on d flips
d - theta = x - (theta - tau). So the test rejects when -tau lies outside CI(x), and its power at tau is the share of
noise draws x whose interval excludes -tau. The t interval moves the same way: its centre moves by tau and its
leave-one-out variance does not move. One interval per draw thus gives the power at every tau, and the multiplier a
test needs is the smallest tau whose power reaches the target, over the estimate's standard error,
sqrt(sum_k w_k^2 E x_k^2).

Two cases have closed forms (CLAUDE.md invariant 8), and the simulation is tested against both.

- alpha 2^K < 2. The identity and its mirror always count toward the p-value, so with all 2^K patterns it is at
  least 2 / 2^K, above alpha: the test never rejects, and no effect is detectable at any power.
- 2 <= alpha 2^K < 4. The test rejects only when no pattern but those two counts. If every w_k d_k is positive, any
  other pattern lowers |sum_k s_k w_k d_k| below sum_k w_k d_k, so none counts; if the signs are mixed, flipping
  the negative terms gives sum_k w_k |d_k| > |sum_k w_k d_k|, so that pattern and its mirror count too. The test
  therefore rejects exactly when every contrast has the same sign, and on independent Gaussian contrasts with
  standard deviations sigma_k its power at tau is prod_k Phi(tau / sigma_k) + prod_k Phi(-tau / sigma_k).

The draws. Gaussian contrasts x_k ~ N(0, sigma_k^2), independent; s_k h_k has the same law as h_k for symmetric h_k,
so the coins need no separate draw there. The test's patterns are the library's: all 2^K when K <= 14, else 20,000
drawn (``effects._sign_patterns``). On held-out windows (``held_out``) the contrasts are a real design's: every run
of X consecutive held-out periods is one window, as in ``trimmed_power``, and each window takes every coin pattern
when there are at most ``coins`` of them, else ``coins`` drawn ones. There the standard error is exact over the
coins and pooled over the windows, sqrt(mean_j sum_k w_k^2 h_kj^2), so the measured multiplier is the test's alone
and not the error of a predicted standard error, which ``benchmarks/cases/pangeo_power.py`` measures.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import brentq
from scipy.stats import norm, t as _t

from mlsynth.utils.pangeo_helpers import effects as ef

_RESULTS = Path(__file__).resolve().parent / "power_flip_results"
_ELEMENTS = 2 ** 21                    # pattern-by-draw entries per chunk of flip_intervals


def normal_multiplier(alpha: float, power: float) -> float:
    """z_{1-alpha/2} + z_{power}, power.py's multiplier."""
    return float(norm.ppf(1.0 - alpha / 2.0) + norm.ppf(power))


def flip_intervals(X, wn, signs, alpha: float, *, chunk: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """``effects._inverted_interval`` on every row of ``X`` (draws by pairs), batched over the rows: ``(lo, hi)``."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    wn = np.asarray(wn, dtype=float)
    signs = np.asarray(signs, dtype=float)
    n = signs.shape[0]
    att = X @ wn
    m = int(np.floor(alpha * n)) + 1
    if m > n:
        return att.copy(), att.copy()
    B = signs @ wn
    qa = B * B - 1.0
    whole = np.abs(qa) <= 1e-12
    den = np.where(whole, -1.0, 2.0 * qa)[:, None]
    step = int(chunk) if chunk else max(1, _ELEMENTS // n)
    lo = np.empty(att.size)
    hi = np.empty(att.size)
    for i in range(0, att.size, step):
        a = att[i:i + step][None, :]
        A = signs @ (wn[:, None] * X[i:i + step].T)
        qb = -2.0 * (A * B[:, None] - a)
        qc = A * A - a * a
        root = np.sqrt(np.maximum(qb * qb - 4.0 * qa[:, None] * qc, 0.0))
        r1, r2 = (-qb - root) / den, (-qb + root) / den
        low = np.where(whole[:, None], -np.inf, np.minimum(np.minimum(r1, r2), a))
        high = np.where(whole[:, None], np.inf, np.maximum(np.maximum(r1, r2), a))
        lo[i:i + step] = np.partition(low, m - 1, axis=0)[m - 1]
        hi[i:i + step] = np.partition(high, n - m, axis=0)[n - m]
    return lo, hi


def t_intervals(X, wn, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    """att -+ t_{K-1, 1-alpha/2} times the leave-one-out standard error on every row of ``X``: ``ci_lower``,
    ``ci_upper`` of ``effects._randomization_inference``."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    wn = np.asarray(wn, dtype=float)
    if wn.size < 2:
        raise ValueError(f"The t interval needs at least two pairs (t(K - 1) has K - 1 degrees of freedom); "
                         f"got {wn.size}.")
    att = X @ wn
    se = np.sqrt([ef._loo_variance(x, wn) for x in X])
    tc = float(_t.ppf(1.0 - alpha / 2.0, wn.size - 1))
    return att - tc * se, att + tc * se


def power_at(lo, hi, tau: float) -> float:
    """The share of draws whose interval excludes -tau: the power of the test of no effect when every pair's effect
    is tau (module docstring). The intervals are closed, as the library's are."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    return float(np.mean((lo > -tau) | (hi < -tau)))


def required_multiplier(lo, hi, se: float, power: float) -> float:
    """inf{tau >= 0 : power_at(lo, hi, tau) >= power} / se; ``inf`` when no effect reaches the power.

    A draw starts to reject once tau passes -lo, and stops once tau passes -hi when hi < 0. Between two successive
    values of -lo the power can only fall, so the infimum is 0 or one of them.
    """
    lo = np.asarray(lo, dtype=float).ravel()
    hi = np.asarray(hi, dtype=float).ravel()
    if lo.shape != hi.shape:
        raise ValueError(f"The intervals' ends must have the same length; got {lo.size} and {hi.size}.")
    if not 0.0 < power < 1.0:
        raise ValueError(f"The power must lie strictly between 0 and 1; got {power}.")
    if not (np.isfinite(se) and se > 0):
        raise ValueError(f"The standard error must be positive and finite; got {se}.")
    R = lo.size
    if np.mean((lo > 0) | (hi < 0)) >= power:
        return 0.0
    u = np.sort(-lo[np.isfinite(lo)])
    v = np.sort(-hi)
    cand = u[u >= 0]
    up = np.searchsorted(u, cand, side="right")                 # draws with lo >= -c
    down = v.size - np.searchsorted(v, cand, side="right")      # draws with hi < -c
    hit = np.flatnonzero((up + down) / R >= power)
    return float(cand[hit[0]] / se) if hit.size else float("inf")


def same_sign_power(tau: float, sd) -> float:
    """prod_k Phi(tau / sigma_k) + prod_k Phi(-tau / sigma_k): the test's power when 2 <= alpha 2^K < 4, on
    independent Gaussian contrasts (module docstring)."""
    z = tau / np.asarray(sd, dtype=float)
    return float(np.exp(np.sum(norm.logcdf(z))) + np.exp(np.sum(norm.logcdf(-z))))


def _same_sign_multiplier(sd: np.ndarray, se: float, power: float) -> float:
    top = 1.0
    while same_sign_power(top, sd) < power:
        top *= 2.0
    return float(brentq(lambda tau: same_sign_power(tau, sd) - power, 0.0, top, xtol=1e-12) / se)


def gaussian(K: int, alpha: float, power: float, *, R: int, seed: Union[int, Sequence[int]], weights=None,
             sd=None, closed_form: bool = True) -> Dict[str, float]:
    """The multipliers the sign-flip test (``flip``) and the t interval (``t``) need on ``R`` Gaussian draws, beside
    the normal multiplier and t_{K-1, 1-alpha/2} + t_{K-1, power} (``t_approx``). ``closed_form=False`` simulates
    the sign-flip test in the two closed-form cases as well."""
    if K < 1:
        raise ValueError(f"A design needs at least one pair; got {K}.")
    wn = np.full(K, 1.0 / K) if weights is None else np.asarray(weights, dtype=float) / np.sum(weights)
    sd = np.ones(K) if sd is None else np.asarray(sd, dtype=float)
    se = float(np.sqrt(np.sum(wn ** 2 * sd ** 2)))
    rng = np.random.default_rng(seed)
    signs, exact = ef._sign_patterns(K, rng=rng)
    X = rng.normal(size=(R, K)) * sd
    n_flips = alpha * signs.shape[0]
    if closed_form and exact and n_flips < 2:
        flip = float("inf")
    elif closed_form and exact and n_flips < 4:
        flip = _same_sign_multiplier(sd, se, power)
    else:
        flip = required_multiplier(*flip_intervals(X, wn, signs, alpha), se, power)
    tmult = required_multiplier(*t_intervals(X, wn, alpha), se, power) if K >= 2 else float("nan")
    t_approx = float(_t.ppf(1.0 - alpha / 2.0, K - 1) + _t.ppf(power, K - 1)) if K >= 2 else float("nan")
    return {"K": int(K), "n_eff": float(1.0 / np.sum(wn ** 2)), "flip": flip, "t": tmult,
            "normal": normal_multiplier(alpha, power), "t_approx": t_approx, "exact": bool(exact), "draws": int(R)}


def window_contrasts(D, X: int) -> np.ndarray:
    """The pairs' contrasts on every run of ``X`` consecutive held-out periods: (windows, pairs), from residuals
    ``D`` (pairs, periods)."""
    D = np.atleast_2d(np.asarray(D, dtype=float))
    if not 1 <= X <= D.shape[1]:
        raise ValueError(f"A window of {X} periods needs between 1 and the {D.shape[1]} held-out periods.")
    return sliding_window_view(D, X, axis=1).mean(axis=-1).T


def held_out(D, *, X: int, sizes: Sequence[int], subsets: int, coins: int, alpha: float, power: float,
             seed: int) -> List[Dict[str, float]]:
    """Both tests' multipliers, and their power at the normal multiplier, on held-out windows of random subsets of
    ``sizes`` pairs from the residuals ``D`` (pairs, periods), equally weighted (module docstring)."""
    H = window_contrasts(D, X)
    n_windows, n_pairs = H.shape
    rng = np.random.default_rng(seed)
    z = normal_multiplier(alpha, power)
    rows = []
    for K in sizes:
        if K > n_pairs:
            raise ValueError(f"A subset of {K} pairs needs at least that many pairs; the residuals have {n_pairs}.")
        signs, exact = ef._sign_patterns(K, rng=rng)
        if 2 ** K <= coins:
            coin = np.array(np.meshgrid(*[(-1.0, 1.0)] * K, indexing="ij")).reshape(K, -1).T
        else:
            coin = rng.choice((-1.0, 1.0), size=(coins, K))
        wn = np.full(K, 1.0 / K)
        for s in range(subsets):
            h = H[:, np.sort(rng.choice(n_pairs, size=K, replace=False))]
            Xd = (h[:, None, :] * coin[None, :, :]).reshape(-1, K)
            a2 = wn ** 2 * np.mean(h ** 2, axis=0)
            se = float(np.sqrt(np.sum(a2)))
            lo, hi = flip_intervals(Xd, wn, signs, alpha)
            lo_t, hi_t = t_intervals(Xd, wn, alpha)
            rows.append({"K": int(K), "subset": s, "windows": int(n_windows), "draws": int(Xd.shape[0]),
                         "exact": bool(exact), "se": se, "k_eff": float(np.sum(a2) ** 2 / np.sum(a2 ** 2)),
                         "flip": required_multiplier(lo, hi, se, power),
                         "t": required_multiplier(lo_t, hi_t, se, power),
                         "power_at_normal": power_at(lo, hi, z * se),
                         "t_power_at_normal": power_at(lo_t, hi_t, z * se)})
    return rows


def held_out_model(D, *, X: int, sizes: Sequence[int], subsets: int, coins: int, alpha: float, power: float,
                   seed: int, R: int) -> List[Dict[str, float]]:
    """What a Gaussian model of each subset ``held_out`` draws with the same arguments predicts: the sign-flip test's
    multiplier on independent Gaussian contrasts whose standard deviations are the pairs' root mean square window
    contrasts (``model``, from ``gaussian`` with ``R`` draws), and t_{K-1, 1-alpha/2} + t_{K-1, power}
    (``t_approx``). The model's standard error is the subset's held-out one. The generator is drawn from in
    ``held_out``'s order, the patterns and coins before the subsets, so the rows pair up with its rows."""
    H = window_contrasts(D, X)
    n_pairs = H.shape[1]
    rng = np.random.default_rng(seed)
    rows = []
    for K in sizes:
        if K > n_pairs:
            raise ValueError(f"A subset of {K} pairs needs at least that many pairs; the residuals have {n_pairs}.")
        ef._sign_patterns(K, rng=rng)
        if 2 ** K > coins:
            rng.choice((-1.0, 1.0), size=(coins, K))
        wn = np.full(K, 1.0 / K)
        for s in range(subsets):
            h = H[:, np.sort(rng.choice(n_pairs, size=K, replace=False))]
            a2 = wn ** 2 * np.mean(h ** 2, axis=0)
            r = gaussian(K, alpha, power, R=R, seed=(seed, K, s), sd=np.sqrt(np.mean(h ** 2, axis=0)))
            rows.append({"K": int(K), "subset": s, "se": float(np.sqrt(np.sum(a2))),
                         "k_eff": float(np.sum(a2) ** 2 / np.sum(a2 ** 2)), "model": r["flip"],
                         "t_approx": r["t_approx"]})
    return rows


def read_log(path) -> List[Dict[str, Any]]:
    """The rows of a part's log: one dict per line not starting with ``#``, its ``key=value`` fields read as int,
    float or bool where they parse, else kept as text."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        row: Dict[str, Any] = {}
        for field in line.split():
            key, value = field.split("=", 1)
            if value in ("True", "False"):
                row[key] = value == "True"
                continue
            for kind in (int, float):
                try:
                    row[key] = kind(value)
                    break
                except ValueError:
                    pass
            else:
                row[key] = value
        rows.append(row)
    return rows


def held_out_summary(real: Sequence[Dict[str, Any]], model: Sequence[Dict[str, Any]],
                     normal: float) -> List[Dict[str, Any]]:
    """By number of pairs, the quartiles over the subsets of the realized sign-flip multiplier over the normal one,
    over the Gaussian model's and over t_approx, and of the test's power at the normal multiplier. ``real`` and
    ``model`` are the rows of ``held_out`` and ``held_out_model``, which must name the same subsets."""
    if [(r["K"], r["subset"]) for r in real] != [(m["K"], m["subset"]) for m in model]:
        raise ValueError("The held-out rows and the model's rows must name the same (K, subset) in the same order.")
    q = (0.25, 0.5, 0.75)
    out = []
    for K in sorted({int(r["K"]) for r in real}):
        pairs = [(r, m) for r, m in zip(real, model) if r["K"] == K]
        flip = np.array([r["flip"] for r, _ in pairs], dtype=float)
        out.append({"K": K, "subsets": len(pairs),
                    "flip_normal": tuple(np.quantile(flip / normal, q)),
                    "flip_model": tuple(np.quantile(flip / np.array([m["model"] for _, m in pairs]), q)),
                    "flip_t": tuple(np.quantile(flip / np.array([m["t_approx"] for _, m in pairs]), q)),
                    "power_at_normal": tuple(np.quantile([r["power_at_normal"] for r, _ in pairs], q))})
    return out


def lognormal_weights(K: int, spread: float) -> np.ndarray:
    """Weights exp(spread z_k) at the normal quantiles z_k = Phi^{-1}((k - 1/2) / K), normalised: equal at 0."""
    w = np.exp(spread * norm.ppf((np.arange(K) + 0.5) / K))
    return w / w.sum()


def _log(part: str) -> logging.Logger:  # pragma: no cover - the study run
    _RESULTS.mkdir(exist_ok=True)
    log = logging.getLogger(f"power_flip.{part}")
    log.setLevel(logging.INFO)
    handler = logging.FileHandler(_RESULTS / f"{part}.log", mode="w")
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    return log


def _row(r: Dict[str, float], keys: Sequence[str]) -> str:  # pragma: no cover - the study run
    return " ".join(f"{k}={r[k]:.4f}" if isinstance(r[k], float) else f"{k}={r[k]}" for k in keys)


def main(argv: Sequence[str]) -> None:  # pragma: no cover - the study run
    """``python -m benchmarks.studies.supergeo.power_flip gaussian|weights|held_out|held_out_model|summary [csv]``:
    each part writes ``power_flip_results/<part>.log`` line by line. ``held_out`` and ``held_out_model`` read
    google/trimmed_match's ``example_data_for_design.csv`` (the path given, else the pinned clone of
    ``benchmarks/reference/clone_trimmed_match.py``) and draw the same subsets; ``summary`` reads the other four
    logs."""
    part = argv[0]
    log = _log(part)
    alpha, power = 0.05, 0.80
    log.info(f"# power_flip {part}: alpha {alpha}, power {power}, normal multiplier "
             f"{normal_multiplier(alpha, power):.4f}")
    t0 = time.time()
    keys = ("K", "n_eff", "flip", "t", "normal", "t_approx", "exact", "draws")
    if part == "gaussian":
        for K in list(range(1, 21)) + [25, 30, 40, 47, 60, 87]:
            R = 20_000 if K <= 14 else 10_000
            log.info(_row(gaussian(K, alpha, power, R=R, seed=K), keys) + f" s={time.time() - t0:.0f}")
    elif part == "weights":
        for K in (8, 12, 20, 40):
            for spread in (0.0, 0.75, 1.5):
                wn = lognormal_weights(K, spread)
                for name, sd in (("flat", np.ones(K)), ("sqrt", wn ** -0.5)):
                    r = gaussian(K, alpha, power, R=10_000, seed=K, weights=wn, sd=sd)
                    a2 = wn ** 2 * sd ** 2
                    r["k_eff"] = float(np.sum(a2) ** 2 / np.sum(a2 ** 2))
                    r["t_approx_eff"] = float(_t.ppf(1 - alpha / 2, r["n_eff"] - 1) + _t.ppf(power, r["n_eff"] - 1))
                    log.info(f"spread={spread} sd={name} "
                             + _row(r, keys + ("k_eff", "t_approx_eff")) + f" s={time.time() - t0:.0f}")
    elif part in ("held_out", "held_out_model"):
        D = _tm_residuals(argv[1] if len(argv) > 1 else None)
        log.info(f"# {D.shape[0]} pairs, {D.shape[1]} held-out weeks, X = 4")
        if part == "held_out":
            run = held_out
            hk = ("K", "subset", "windows", "draws", "exact", "se", "k_eff", "flip", "t", "power_at_normal",
                  "t_power_at_normal")
        else:
            def run(D, **kw):
                return held_out_model(D, R=4_000, **kw)
            hk = ("K", "subset", "se", "k_eff", "model", "t_approx")
        plan = [((K,), 40, K) for K in (6, 7, 8, 10, 12, 14, 20, 30, 45)] + [((D.shape[0],), 1, 0)]
        for sizes, subsets, seed in plan:
            for r in run(D, X=4, sizes=sizes, subsets=subsets, coins=1024, alpha=alpha, power=power, seed=seed):
                log.info(_row(r, hk) + f" s={time.time() - t0:.0f}")
    elif part == "summary":
        _summary(log, normal_multiplier(alpha, power))
    else:
        raise SystemExit(f"unknown part {part!r}")
    log.info(f"# done in {time.time() - t0:.0f} s")


def _summary(log: logging.Logger, normal: float) -> None:  # pragma: no cover - the study run
    """Tables A to C of the roadmap's phase 5 note, from the four logs."""
    def q(v):  # median [quartiles]
        return f"{v[1]:.3f} [{v[0]:.3f}, {v[2]:.3f}]"

    log.info("# A. Equal weights, Gaussian contrasts: the multiplier each test needs, and over normal and t_approx")
    for r in read_log(_RESULTS / "gaussian.log"):
        log.info(f"K={r['K']} flip={r['flip']:.3f} t={r['t']:.3f} t_approx={r['t_approx']:.3f} "
                 f"flip/normal={r['flip'] / normal:.3f} flip/t_approx={r['flip'] / r['t_approx']:.3f}")
    log.info("# B. Unequal weights: sd flat (sigma_k equal) or sqrt (sigma_k = w_k^-1/2)")
    for r in read_log(_RESULTS / "weights.log"):
        log.info(f"spread={r['spread']} sd={r['sd']} K={r['K']} n_eff={r['n_eff']:.1f} k_eff={r['k_eff']:.1f} "
                 f"flip={r['flip']:.3f} t_approx={r['t_approx']:.3f} t_approx_eff={r['t_approx_eff']:.3f} "
                 f"flip/normal={r['flip'] / normal:.3f}")
    real, model = read_log(_RESULTS / "held_out.log"), read_log(_RESULTS / "held_out_model.log")
    log.info("# C. Held-out windows of the Trimmed Match example design, equal weights: median [quartiles] over "
             "the subsets")
    for r in held_out_summary(real, model, normal):
        log.info(f"K={r['K']} subsets={r['subsets']} flip/normal={q(r['flip_normal'])} "
                 f"flip/model={q(r['flip_model'])} flip/t_approx={q(r['flip_t'])} "
                 f"power_at_normal={q(r['power_at_normal'])}")
    for r, m in zip(real, model):
        if r["subset"] == 0 and r["K"] == max(x["K"] for x in real):
            log.info(f"every pair: K={r['K']} flip={r['flip']:.3f} model={m['model']:.3f} "
                     f"t_approx={m['t_approx']:.3f} power_at_normal={r['power_at_normal']:.3f}")


def _tm_residuals(path: Optional[str]) -> np.ndarray:  # pragma: no cover - the study run
    """The held-out plain difference-in-differences residuals (``SupergeoPair.ratio_resid``) of PANGEO's pairs on
    google/trimmed_match's example data summed to weeks, the design ``benchmarks/cases/pangeo_power.py`` fits."""
    import warnings

    import pandas as pd

    from mlsynth import PANGEO

    if path is None:
        from benchmarks.reference.clone_trimmed_match import ensure_clone

        path = ensure_clone() / "trimmed_match" / "example_datasets" / "example_data_for_design.csv"
    d = pd.read_csv(path, parse_dates=["date"])
    d["week"] = (d["date"] - d["date"].min()).dt.days // 7
    w = d.groupby(["geo", "week"], as_index=False)["response"].sum()
    w["arm"] = "A"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = PANGEO(dict(df=w, outcome="response", unitid="geo", time="week", arm="arm", max_supergeo_size=1,
                          compute_power=True, display_graphs=False, refit_design=False)).fit()
    pairs = [p for design in res.arm_designs.values() for p in design.pairs]
    return np.vstack([np.asarray(p.ratio_resid, dtype=float) for p in pairs])


if __name__ == "__main__":  # pragma: no cover - the study run
    main(sys.argv[1:])
