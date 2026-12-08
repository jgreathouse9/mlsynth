"""Pairs on a fitted prognostic index against the totals' pairs and PANGEO's trajectory matchings, by held-out MDE
(PANGEO_ROADMAP.md, phase 5b, the design half).

``python -m benchmarks.studies.supergeo.prognostic data [csv]`` and ``... sim`` write
``prognostic_results/<part>.log`` line by line; the README's section "Pairs on a prognostic index" reports them.
``csv`` is google/trimmed_match's ``example_data_for_design.csv`` (default: the pinned clone).

Bai (2022; SOURCES.md, ``bai2022optimality``) shows that among stratified randomizations that treat each unit with
probability one half, the mean squared error of the difference in means is least when the units are paired as
neighbours in the order of g(x) = E[Y(1) + Y(0) | X = x] (Theorem 1, p. 3920), and that with a constant effect
that order is the order of E[Y(0) | X] (eq. 9, p. 3922), which data from before the experiment can estimate.
PANGEO analyses a geo experiment by difference in differences, so the outcome whose order matters is a market's
change from the reference window R to the test window W,

    Delta_i = |W| (mean over W of y_i - mean over R of y_i),

and at a fixed budget B the estimate that divides the pairs' summed contrasts in change by B has variance S / B^2
over the coins, S the design's score, the sum over its pairs of (Delta_a - Delta_b)^2 (phase 5's closed form,
Chen et al. 2023 eq. 3, with each market's change in place of its test-window response). Two designs compare on a
split by the ratio of their held-out MDEs, sqrt(S_arm / S_base).

A split of a panel of T periods starts its test window at period d: W = [d, d + X), R = [d - L_R, d), and the
estimation window E = [d - L_R - L_E, d - L_R). Every design except the planted and the oracle reads only the
periods before R. The designs, each a pairing of all the markets:

- ``total``: neighbours in the order of the markets' totals over E, the objective of the supergeo paper and
  PANGEO's closed form at Q = 1 (``pairs.sorted_pairing``);
- ``trajectory``: the least-cost pairing under PANGEO's default cost, the squared deviations over E of a pair's
  gap from its mean (``parallelism.split_cost``, ``ss_res``), by the blossom matcher: PANGEO's default design at
  Q = 1;
- ``trajectory_cov``: the same cost plus PANGEO's covariate penalty (``parallelism.covariate_imbalance``, each
  covariate standardized by its population standard deviation, weights 1);
- ``index``: neighbours in the order of a fitted prognostic index of the change (Bai's eq. 9 with the change as the
  outcome). Training window j starts at a_j = d - L_R - X - jX, for j = 0, 1, ... while a_j >= 3 L_R, so the
  latest ends where R starts: its target is the change over [a_j, a_j + X) against [a_j - L_R, a_j), and its
  features come from before that reference window: the level (the mean over [a_j - 2 L_R, a_j - L_R)), the recent
  change (that level less the mean over the L_R periods before it), and with covariates each covariate and each
  covariate times the level. The slopes are the least-squares fit with a fixed effect per training window,
  computed by centring each window's features and targets over the markets (the slopes of the regression with one
  intercept per window, pinned in the tests), and the index is the features at d times the slopes. A fixed effect
  absorbs what moves every market alike in a window, which the pairs' contrasts cancel;
- ``loading``: neighbours in the order of the markets' loadings on the training windows' common component, the
  first right singular vector of the windows' changes (one row a window, each less its mean over the markets).
  When a window's change is a number of the window times a loading per market, Bai's index at d is that number
  times the loading, whose pairs do not depend on the number or its sign; this index reads the loading off the
  history without assuming the number stays the same from window to window, as the slopes of ``index`` do;
- ``planted``: neighbours in the order of the mean path's change, on simulated panels: the order Bai's theorem
  names, known;
- ``oracle``: neighbours in the order of the realized change, the least score of any pairing (the exchange
  argument of ``pairs.py``): no design reaches below it.

Every sort is a closed form (CLAUDE.md invariant 8); the trajectory costs are a function of two markets' paths and
have none, so those pairings go to the matcher. The fit is ``numpy.linalg.lstsq`` (an SVD; invariant 9).

The simulated panels (``simulate``) plant the index: market i has size a_i, a covariate c_i and a yearly growth
b_i = 0.05 + growth_sd (rho c_i + sqrt(1 - rho^2) u_i); its mean path is a_i (1 + season sin(2 pi t / 52)) +
a_i b_i t / 52 over weeks t, and its noise noise sqrt(a_i) times a stationary AR(1) series. The mean change at a
split is a_i (S_d + b_i K) for two numbers of the split, so with growth_sd = 0 it orders the markets by size
(the totals' order, up to noise), and with growth_sd > 0 the order depends on the growth, which the covariate
predicts in part when rho is not 0 and the recent change in part always.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from mlsynth.utils.pangeo_helpers.matching import min_weight_matching
from mlsynth.utils.pangeo_helpers.pairs import sorted_pairing
from mlsynth.utils.pangeo_helpers.parallelism import covariate_imbalance, split_cost

ARMS = ("total", "trajectory", "trajectory_cov", "index", "loading", "planted", "oracle")
PANELS = {  # the data panels' windows, in their own periods
    "tmd": dict(X=28, L_R=28, L_E=56, stride=14),    # google/trimmed_match's example geos, daily
    "geolift": dict(X=14, L_R=7, L_E=28, stride=7),  # GeoLift's 40 markets, daily
    "urate": dict(X=3, L_R=3, L_E=12, stride=1),     # the 50 states' unemployment rates, monthly
}
SIM = dict(X=4, L_R=4, L_E=26, stride=4)             # the simulated panels, weekly
SIM_T = 104
SIM_CELLS = ((0.0, 0.0), (0.1, 0.0), (0.1, 0.8), (0.3, 0.0), (0.3, 0.8))  # (growth_sd, rho)
SIM_N = (40, 80)
SIM_NOISE = (0.1, 0.5, 2.0)
SIM_SEEDS = 10
_HERE = Path(__file__).resolve().parent
_RESULTS = _HERE / "prognostic_results"

Pairs = List[Tuple[int, int]]


def _positive_int(name: str, v) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
        raise ValueError(f"{name} must be a positive integer, not {v!r}")
    return int(v)


def splits(T: int, *, X: int, L_R: int, L_E: int, stride: int) -> List[dict]:
    """The study's splits of a panel of T periods, as dicts of the test window's start ``d``, the windows ``W``,
    ``R`` and ``E`` as half-open ranges of periods, and the training windows' starts ``train``, latest first.

    The first split starts at the least d that leaves an estimation window, d - L_R - L_E >= 0, and one training
    window, d - 4 L_R - X >= 0; the next ones every ``stride`` periods while the test window fits. Raises
    ValueError for a length or stride that is not a positive integer, and for a panel too short for one split.
    """
    X, L_R = _positive_int("X", X), _positive_int("L_R", L_R)
    L_E, stride = _positive_int("L_E", L_E), _positive_int("stride", stride)
    out = []
    d0 = max(4 * L_R + X, L_R + L_E)
    for d in range(d0, T - X + 1, stride):
        out.append(dict(d=d, W=(d, d + X), R=(d - L_R, d), E=(d - L_R - L_E, d - L_R),
                        train=list(range(d - L_R - X, 3 * L_R - 1, -X))))
    if not out:
        raise ValueError(f"no split fits a panel of {T} periods: the first test window would end at period "
                         f"{d0 + X}")
    return out


def change(Y: np.ndarray, r: Tuple[int, int], w: Tuple[int, int]) -> np.ndarray:
    """Each market's change: the window w's length times its mean over w less its mean over r."""
    (r0, r1), (w0, w1) = r, w
    return (w1 - w0) * (Y[w0:w1].mean(0) - Y[r0:r1].mean(0))


def score(delta: np.ndarray, pairs: Pairs) -> float:
    """The sum over the pairs of the squared difference of the two markets' changes."""
    d = np.array([delta[a] - delta[b] for a, b in pairs], dtype=float)
    return float(d @ d)


def _check(Y, cov=None, M=None):
    """The panel as floats with the covariates as one row per market; raises ValueError for a panel that is not
    periods by markets with an even number of markets, at least two, or not finite, and for covariates or a mean
    path that do not match it."""
    Y = np.asarray(Y, dtype=float)
    if Y.ndim != 2:
        raise ValueError(f"the panel must be two-dimensional, periods by markets, not of shape {Y.shape}")
    n = Y.shape[1]
    if n < 2 or n % 2:
        raise ValueError(f"the panel needs an even number of markets, at least two, to pair; it has {n}")
    bad = np.argwhere(~np.isfinite(Y))
    if len(bad):
        raise ValueError(f"the panel is missing or not finite at period {bad[0][0]}, market {bad[0][1]}")
    C = None
    if cov is not None:
        C = np.asarray(cov, dtype=float)
        C = C[:, None] if C.ndim == 1 else C
        if C.ndim != 2 or C.shape[0] != n:
            raise ValueError(f"the covariates need one row per market ({n}), not shape {np.shape(cov)}")
        if not np.isfinite(C).all():
            raise ValueError("the covariates are missing or not finite")
    if M is not None:
        M = np.asarray(M, dtype=float)
        if M.shape != Y.shape:
            raise ValueError(f"the mean path needs the panel's shape {Y.shape}, not {M.shape}")
        if not np.isfinite(M).all():
            raise ValueError("the mean path is missing or not finite")
    return Y, C, M


def _imbalance(C: np.ndarray) -> np.ndarray:
    """PANGEO's covariate penalty between every two markets, each covariate standardized by its population
    standard deviation (1 where that is 0, as ``setup.py`` does)."""
    sc = C.std(axis=0)
    sc = np.where(sc > 1e-12, sc, 1.0)
    n = len(C)
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            W[i, j] = W[j, i] = covariate_imbalance(C[i], C[j], sc)
    return W


def trajectory_costs(Y: np.ndarray, s: dict, cov=None) -> np.ndarray:
    """PANGEO's ss_res cost over the estimation window between every two markets, plus with covariates its
    covariate penalty; the diagonal is 0."""
    E0, E1 = s["E"]
    P = np.asarray(Y, dtype=float)[E0:E1]
    n = P.shape[1]
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            W[i, j] = W[j, i] = split_cost(P[:, i], P[:, j], "ss_res")
    if cov is not None:
        C = np.asarray(cov, dtype=float)
        W = W + _imbalance(C.reshape(len(C), -1))
    return W


def features(Y: np.ndarray, a: int, L_R: int, cov=None) -> np.ndarray:
    """The index's features of every market at a window starting at period a: the level (the mean over
    [a - 2 L_R, a - L_R)), the change (that level less the mean over [a - 3 L_R, a - 2 L_R)), then with covariates
    each covariate, then each covariate times the level."""
    level = Y[a - 2 * L_R:a - L_R].mean(0)
    cols = [level, level - Y[a - 3 * L_R:a - 2 * L_R].mean(0)]
    if cov is not None:
        C = np.asarray(cov, dtype=float).reshape(len(level), -1)
        cols += [C, C * level[:, None]]
    return np.column_stack(cols)


def training(Y: np.ndarray, s: dict, cov=None) -> Tuple[np.ndarray, np.ndarray]:
    """The index's training rows, latest window first and markets in order within a window: each window's features
    and its change against its own reference window, each less its mean over the markets in that window."""
    L_R, X = s["R"][1] - s["R"][0], s["W"][1] - s["W"][0]
    F, y = [], []
    for a in s["train"]:
        f, t = features(Y, a, L_R, cov), change(Y, (a - L_R, a), (a, a + X))
        F.append(f - f.mean(0))
        y.append(t - t.mean())
    return np.vstack(F), np.concatenate(y)


def fit(F: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The least-squares coefficients of y on F (the minimum-norm ones when F's columns are dependent)."""
    return np.linalg.lstsq(F, y, rcond=None)[0]


def index(Y: np.ndarray, s: dict, cov=None) -> np.ndarray:
    """The fitted prognostic index of every market at the split: its features at d times the training slopes."""
    return features(Y, s["d"], s["R"][1] - s["R"][0], cov) @ fit(*training(Y, s, cov))


def loading(Y: np.ndarray, s: dict) -> np.ndarray:
    """Every market's loading on the training windows' common component: the first right singular vector of the
    matrix of the windows' changes (one row a window), each row less its mean over the markets, signed so that its
    largest entry in absolute value is positive."""
    L_R, X = s["R"][1] - s["R"][0], s["W"][1] - s["W"][0]
    D = np.vstack([change(Y, (a - L_R, a), (a, a + X)) for a in s["train"]])
    v = np.linalg.svd(D - D.mean(1, keepdims=True), full_matrices=False)[2][0]
    return v if v[np.argmax(np.abs(v))] > 0 else -v


def designs(Y: np.ndarray, s: dict, cov=None, M=None) -> Dict[str, Pairs]:
    """Each arm's pairing of the markets at the split, in ``ARMS`` order: ``trajectory_cov`` only with
    covariates and ``planted`` only with a mean path."""
    Y, C, M = _check(Y, cov, M)
    E0, E1 = s["E"]
    W = trajectory_costs(Y, s)
    out = {"total": sorted_pairing(Y[E0:E1].sum(0)), "trajectory": min_weight_matching(W)["pairs"]}
    if C is not None:
        out["trajectory_cov"] = min_weight_matching(W + _imbalance(C))["pairs"]
    out["index"] = sorted_pairing(index(Y, s, C))
    out["loading"] = sorted_pairing(loading(Y, s))
    if M is not None:
        out["planted"] = sorted_pairing(change(M, s["R"], s["W"]))
    out["oracle"] = sorted_pairing(change(Y, s["R"], s["W"]))
    return {arm: out[arm] for arm in ARMS if arm in out}


def study(Y: np.ndarray, *, X: int, L_R: int, L_E: int, stride: int, cov=None, M=None) -> List[dict]:
    """One row per split, in order: the split's ``d`` and each arm's held-out score, the score of its design on
    the realized change over the split's windows."""
    Y, C, M = _check(Y, cov, M)
    rows = []
    for s in splits(Y.shape[0], X=X, L_R=L_R, L_E=L_E, stride=stride):
        delta = change(Y, s["R"], s["W"])
        rows.append({"d": s["d"], **{arm: score(delta, p) for arm, p in designs(Y, s, C, M).items()}})
    return rows


def ratio(s_arm: float, s_base: float) -> float:
    """The ratio of two designs' held-out MDEs, sqrt(s_arm / s_base): 1 for two zero scores, infinite for a
    positive score against a zero one."""
    if s_base > 0:
        return float(np.sqrt(s_arm / s_base))
    return 1.0 if s_arm == 0 else float("inf")


def summary(rows: Sequence[dict], base: str = "total") -> Dict[str, dict]:
    """Per arm, in the rows' order: the median, least and greatest MDE ratio to ``base`` over the splits, the
    number of splits where it is above 1, and the number of splits. Raises ValueError for no rows and for a base
    the rows do not hold."""
    if not rows:
        raise ValueError("a summary of no rows")
    if base not in rows[0]:
        raise ValueError(f"the rows hold no arm {base!r}")
    out = {}
    for arm in rows[0]:
        if arm == "d":
            continue
        r = np.array([ratio(row[arm], row[base]) for row in rows])
        out[arm] = dict(median=float(np.median(r)), min=float(r.min()), max=float(r.max()), above=int((r > 1).sum()),
                        splits=len(rows))
    return out


def simulate(n: int, T: int, seed: int, *, growth_sd: float, rho: float, noise: float, size_sd: float = 1.0,
             season: float = 0.2, phi: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A simulated weekly panel of n markets over T weeks, as ``(Y, c, M)``: the panel (T by n), the covariate and
    the mean path.

    Market i has size a_i = 100 exp(size_sd z_i), covariate c_i and yearly growth
    b_i = 0.05 + growth_sd (rho c_i + sqrt(1 - rho^2) u_i), with z, c and u standard normal; its mean path is
    a_i (1 + season sin(2 pi t / 52)) + a_i b_i t / 52, and Y adds noise sqrt(a_i) e_it, e_i a stationary AR(1)
    series of coefficient phi with standard normal innovations. The mean path and the covariate are drawn before
    the noise, so they do not depend on ``noise`` or ``phi``. Raises ValueError for n or T not a positive integer,
    rho outside [-1, 1], phi outside (-1, 1), and a negative or non-finite noise, growth_sd or size_sd.
    """
    n, T = _positive_int("n", n), _positive_int("T", T)
    for name, v in (("noise", noise), ("growth_sd", growth_sd), ("size_sd", size_sd)):
        if not np.isfinite(v) or v < 0:
            raise ValueError(f"{name} must be a non-negative finite number, not {v!r}")
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"rho must be in [-1, 1], not {rho!r}")
    if not -1.0 < phi < 1.0:
        raise ValueError(f"phi must be in (-1, 1) for a stationary series, not {phi!r}")
    rng = np.random.default_rng(seed)
    a = 100.0 * np.exp(size_sd * rng.standard_normal(n))
    c = rng.standard_normal(n)
    b = 0.05 + growth_sd * (rho * c + np.sqrt(1.0 - rho ** 2) * rng.standard_normal(n))
    t = np.arange(T, dtype=float)[:, None]
    M = a * (1 + season * np.sin(2 * np.pi * t / 52)) + a * b * t / 52
    e = np.empty((T, n))
    e[0] = rng.standard_normal(n) / np.sqrt(1 - phi ** 2)
    innovations = rng.standard_normal((T, n))
    for k in range(1, T):
        e[k] = phi * e[k - 1] + innovations[k]
    return M + noise * np.sqrt(a) * e, c, M


# --- the study run ------------------------------------------------------------------------------------------

def _log(part: str) -> logging.Logger:  # pragma: no cover - the study run
    _RESULTS.mkdir(exist_ok=True)
    log = logging.getLogger(f"prognostic.{part}")
    log.setLevel(logging.INFO)
    handler = logging.FileHandler(_RESULTS / f"{part}.log", mode="w")
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    return log


def load(name: str, csv: Optional[str] = None) -> np.ndarray:  # pragma: no cover - the study run
    """A data panel as periods by markets, periods in time order; ``csv`` is the example data's path for
    ``tmd``."""
    import pandas as pd

    root = _HERE.parents[2] / "basedata"
    if name == "tmd":
        if csv is None:
            from benchmarks.reference.clone_trimmed_match import ensure_clone

            csv = ensure_clone() / "trimmed_match" / "example_datasets" / "example_data_for_design.csv"
        d = pd.read_csv(csv, parse_dates=["date"])
        return d.pivot(index="date", columns="geo", values="response").sort_index().to_numpy(float)
    if name == "geolift":
        d = pd.read_csv(root / "geolift_market_data.csv", parse_dates=["date"])
        return d.pivot(index="date", columns="location", values="Y").sort_index().to_numpy(float)
    if name == "urate":
        return pd.read_csv(root / "urate_cps.csv", header=None).to_numpy(float)
    raise ValueError(f"unknown panel {name!r}")


def _fmt(S: Dict[str, dict]) -> str:  # pragma: no cover - the study run
    return " ".join(f"{arm}={v['median']:.3f}[{v['min']:.3f},{v['max']:.3f}]>{v['above']}/{v['splits']}"
                    for arm, v in S.items())


def main(argv: Sequence[str]) -> None:  # pragma: no cover - the study run
    """``data``: the three data panels, every split's ratios and each panel's summary against ``total`` and
    ``trajectory``; ``sim``: the simulation grid, one line a panel and each cell's summary over its seeds."""
    part = argv[0]
    log = _log(part)
    t0 = time.time()
    if part == "data":
        for name, kw in PANELS.items():
            Y = load(name, argv[1] if len(argv) > 1 else None)
            log.info(f"# {name}: {Y.shape[0]} periods, {Y.shape[1]} markets, {kw}")
            rows = study(Y, **kw)
            for r in rows:
                log.info(f"{name} d={r['d']} " + " ".join(f"{a}={ratio(r[a], r['total']):.4f}" for a in r if a != "d"))
            for base in ("total", "trajectory"):
                log.info(f"{name} against {base}: {_fmt(summary(rows, base))} s={time.time() - t0:.0f}")
    elif part == "sim":
        noises = tuple(float(v) for v in argv[1:]) or SIM_NOISE
        for growth_sd, rho in SIM_CELLS:
            for noise in noises:
                for n in SIM_N:
                    pooled = []
                    for seed in range(SIM_SEEDS):
                        Y, c, M = simulate(n, SIM_T, seed, growth_sd=growth_sd, rho=rho, noise=noise)
                        rows = study(Y, **SIM, cov=c, M=M)
                        pooled += rows
                        S = summary(rows)
                        log.info(f"g={growth_sd} rho={rho} noise={noise} n={n} seed={seed} "
                                 + " ".join(f"{a}={v['median']:.4f}" for a, v in S.items()))
                    for base in ("total", "trajectory"):
                        log.info(f"CELL g={growth_sd} rho={rho} noise={noise} n={n} against {base}: "
                                 f"{_fmt(summary(pooled, base))} s={time.time() - t0:.0f}")
    else:
        raise SystemExit(f"unknown part {part!r}")
    log.info(f"# done in {time.time() - t0:.0f} s")


if __name__ == "__main__":  # pragma: no cover - the study run
    main(sys.argv[1:])
