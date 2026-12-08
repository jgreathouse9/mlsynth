"""Heterogeneous iROAS: does trimming, at analysis or at design, bias the estimate, and does the supergeo design avoid it?

Chen, Doudchenko, Jiang, Stein and Ying (2023, arXiv:2301.12044v1, section 2.2) write the ratio estimator under a
proportional heavy-up (Assumption "Proportional spend": a treated geo's spend rises by r times its spend, r set after
the draw so the rise totals the budget B) as

    theta_hat = theta + (1/B) sum_k A_k D_k + err_2 + (1/B) sum_{treated} (theta_g - theta) dS_g,

with theta = sum_g theta_g S_g / sum_g S_g the spend-weighted return over every geo, D_k pair k's response gap without
the treatment, A_k its coin and dS_g = r S_g. The first error averages out over the coins; the last does too when
every geo is in the experiment (eq. (hetero): the spend-weighted deviations sum to zero over all geos). A geo left
out has no chance of treatment, so the last error then averages to the gap between the kept geos' return and theta:
trimming a pair at the analysis or dropping it at the design biases the estimate when the dropped geos' returns
differ from the rest. Their section 4 reports this bias for Trimmed Match on their two advertising panels, with
theta_g = 1 + c Z_g / mean(Z) (c = 0.2 and 0.07) and with theta_g = 1 + U(-0.25, 0.25) (appendix).

This study measures it on public data, the half-synthetic way the paper evaluates: the observed test-window response
is the uninfluenced response Z_g (so err_2 sits inside it), a treated geo's spend rises by r times its test-window
spend, and its response by theta_g r S_g. Two estimators: the ratio sum Y / sum X over the pairs (PANGEO's ratio, the
paper's empirical estimator), and Trimmed Match (Chen and Au 2022) under both rules. Three designs: PANGEO's pairs,
PANGEO's pinned supergeos, and the pairs less their most distant pairs (Trimmed Match Design's candidates are the full
pairing less its most distant pairs). Every estimate is judged against theta over all 174 geos.

Data and windows: those of ``benchmarks/cases/pangeo_vs_tmd.py`` (google/trimmed_match's example design data, 174
geos summed to weeks; test windows of four weeks from weeks 28, 32, ..., 48, each design made from the weeks before
it; the supergeos pinned there). Spend: the test window's ``cost``. Budget: 300000, the design colab's.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mlsynth.utils.pangeo_helpers.trimmed_match import fit_trimmed_match

Group = Tuple[np.ndarray, np.ndarray]
_RESULTS = Path(__file__).resolve().parent / "hetero_iroas_results"
RULES = ("paper", "reference")


def theta_size(Z, c: float) -> np.ndarray:
    """The paper's size model, theta_g = 1 + c Z_g / mean(Z) (section 4.2)."""
    Z = np.asarray(Z, dtype=float)
    return 1.0 + c * Z / Z.mean()


def theta_uniform(n: int, half: float, *, seed: int) -> np.ndarray:
    """The appendix's model, theta_g = 1 + U(-half, half), drawn once from ``seed``."""
    return 1.0 + np.random.default_rng(seed).uniform(-half, half, n)


def target_iroas(theta, S) -> float:
    """theta = sum_g theta_g S_g / sum_g S_g (eq. (theta_hetero_simplify))."""
    theta, S = np.asarray(theta, dtype=float), np.asarray(S, dtype=float)
    return float(theta @ S / S.sum())


def coins(K: int, *, draws: int, seed: int) -> np.ndarray:
    """The coins, one row per draw: every one of the 2^K patterns when they number at most ``draws``, else ``draws``
    fair patterns from ``seed``. Entry +1 treats a group's first half."""
    if 2 ** K <= draws:
        return np.array(list(np.ndindex(*(2,) * K)), dtype=np.int8) * 2 - 1
    return np.random.default_rng(seed).integers(0, 2, size=(draws, K), dtype=np.int8) * 2 - 1


def _halves(groups: Sequence[Group], *cols: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Each column summed over each group's first and second halves."""
    return [(np.array([c[a].sum() for a, _ in groups]), np.array([c[b].sum() for _, b in groups])) for c in cols]


def contrasts(groups: Sequence[Group], A, Z, S, theta, B: float) -> Tuple[np.ndarray, np.ndarray]:
    """Every draw's pair contrasts ``(y, x)``, each (draws, K): treated half less control half of the response with
    the heavy-up's increments, and the treated half's spend rise r S, r = B / (treated spend) on that draw."""
    A = np.asarray(A) > 0
    (zp, zm), (sp, sm), (tp, tm) = _halves(groups, np.asarray(Z, float), np.asarray(S, float),
                                           np.asarray(theta, float) * np.asarray(S, float))
    ST = np.where(A, sp, sm)
    r = B / ST.sum(axis=1)
    y = np.where(A, zp - zm, zm - zp) + r[:, None] * np.where(A, tp, tm)
    return y, r[:, None] * ST


def decompose(groups: Sequence[Group], A, Z, S, theta, B: float, theta_ref: float):
    """The ratio's error against ``theta_ref`` in two parts per draw: (1/B) sum_k A_k D_k and
    (1/B) sum_treated (theta_g - theta_ref) dS_g."""
    A = np.asarray(A) > 0
    (zp, zm), (sp, sm), (tp, tm) = _halves(groups, np.asarray(Z, float), np.asarray(S, float),
                                           np.asarray(theta, float) * np.asarray(S, float))
    ST = np.where(A, sp, sm)
    r = B / ST.sum(axis=1)
    e1 = np.where(A, zp - zm, zm - zp).sum(axis=1) / B
    e3 = r * (np.where(A, tp, tm) - theta_ref * ST).sum(axis=1) / B
    return e1, e3


def _check(groups, Z, S, theta, B) -> None:
    if not (np.isfinite(B) and B > 0):
        raise ValueError(f"The budget must be positive and finite; got {B}.")
    if not (len(Z) == len(S) == len(theta)):
        raise ValueError("Z, S and theta must have the same length.")
    if len(groups) == 0:
        raise ValueError("The design needs at least one group.")
    if any(len(a) == 0 or len(b) == 0 for a, b in groups):
        raise ValueError("A group has an empty half.")
    S = np.asarray(S, float)
    if any(S[a].sum() <= 0 or S[b].sum() <= 0 for a, b in groups):
        raise ValueError("Every half needs positive spend for a heavy-up.")


def simulate(groups: Sequence[Group], Z, S, theta, B: float, *, draws: int, seed: int,
             rules: Sequence[str] = RULES, level: float = 0.95, max_trim_rate: float = 0.25) -> Dict[str, Any]:
    """The ratio and Trimmed Match on every draw of the coins: ``{"target", "empirical", "trimmed": {rule: {estimate,
    lower, upper, trimmed}}}``. The target is theta over every geo in ``Z``, in the design or not."""
    _check(groups, Z, S, theta, B)
    A = coins(len(groups), draws=draws, seed=seed)
    y, x = contrasts(groups, A, Z, S, theta, B)
    out: Dict[str, Any] = dict(target=target_iroas(theta, S), empirical=y.sum(axis=1) / x.sum(axis=1), trimmed={})
    for rule in rules:
        fits = [fit_trimmed_match(y[m], x[m], level=level, max_trim_rate=max_trim_rate, rule=rule)
                for m in range(len(A))]
        out["trimmed"][rule] = dict(estimate=np.array([f.estimate for f in fits]),
                                    lower=np.array([f.ci_lower for f in fits]),
                                    upper=np.array([f.ci_upper for f in fits]),
                                    trimmed=np.array([f.trimmed_per_side for f in fits]))
    return out


def summarize(est, target: float, *, lower=None, upper=None) -> Dict[str, float]:
    """Bias, RMSE and standard deviation of the estimates around ``target``, and the interval's coverage when given."""
    est = np.asarray(est, float)
    s = dict(bias=float(est.mean() - target), rmse=float(np.sqrt(np.mean((est - target) ** 2))),
             sd=float(est.std()))
    if lower is not None:
        s["coverage"] = float(np.mean((np.asarray(lower) <= target) & (target <= np.asarray(upper))))
    return s


def drop_most_distant(groups: Sequence[Group], cost, j: int) -> List[Group]:
    """The design less its ``j`` groups of largest design cost, the rest in their order."""
    if j < 0:
        raise ValueError(f"The number of groups to drop cannot be negative; got {j}.")
    if j >= len(groups):
        raise ValueError(f"Dropping {j} of {len(groups)} groups does not keep at least one.")
    if j == 0:
        return list(groups)
    drop = set(np.argsort(np.asarray(cost, float), kind="stable")[len(groups) - j:].tolist())
    return [g for k, g in enumerate(groups) if k not in drop]


# --- the study run ------------------------------------------------------------------------------------------------

BUDGET = 300000.0
CUTS = (28, 32, 36, 40, 44, 48)
DROPPED = 19                   # the pairs google/trimmed_match's example design file filters (38 of 174 geos)
MODELS = (("homogeneous", 0.0), ("size 0.07", 0.07), ("size 0.2", 0.2), ("uniform 0.25", 0.25))


def _log() -> logging.Logger:  # pragma: no cover - the study run
    _RESULTS.mkdir(exist_ok=True)
    log = logging.getLogger("hetero_iroas")
    log.setLevel(logging.INFO)
    h = logging.FileHandler(_RESULTS / "study.log", mode="w")
    h.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(h)
    log.addHandler(logging.StreamHandler(sys.stderr))
    return log


def _window(cut: int):  # pragma: no cover - the study run
    """Each geo's test-window response, its level-adjusted response (less four times its mean weekly response before
    the cut), its test-window spend and its mean weekly response before the cut, in the order of ``_paths``."""
    import pandas as pd

    from benchmarks.cases import pangeo_vs_tmd as pv
    from benchmarks.reference.clone_trimmed_match import ensure_clone

    d = pd.read_csv(ensure_clone() / "trimmed_match" / "example_datasets" / "example_data_for_design.csv",
                    parse_dates=["date"])
    d["week"] = (d["date"] - d["date"].min()).dt.days // 7
    R = d.groupby(["geo", "week"])["response"].sum().unstack()
    C = d.groupby(["geo", "week"])["cost"].sum().unstack()
    test, pre = R.loc[:, cut:cut + 3].sum(axis=1), R.loc[:, :cut - 1].mean(axis=1)
    return R.index.astype(int).tolist(), test.to_numpy(float), (test - 4.0 * pre).to_numpy(float), \
        C.loc[:, cut:cut + 3].sum(axis=1).to_numpy(float), pre.to_numpy(float), pv


def _designs(cut: int, geos: List[int], pv) -> Dict[str, List[Group]]:  # pragma: no cover - the study run
    row = {g: i for i, g in enumerate(geos)}
    idx = lambda gs: [(np.array([row[g] for g in a]), np.array([row[g] for g in b])) for a, b in gs]  # noqa: E731
    q1 = pv._q1(cut)
    X, prow = pv._paths(cut, q1["n_estimation"])
    cost = np.array([pv._split_cost(X, [prow[g] for g in a], [prow[g] for g in b]) for a, b in q1["groups"]])
    pairs = idx(q1["groups"])
    return dict(pairs=pairs, pairs_less_19=drop_most_distant(pairs, cost, DROPPED),
                supergeos=idx(pv._certified()["designs"][pv._start(cut)]["groups"]))


def main(argv: Sequence[str]) -> None:  # pragma: no cover - the study run
    """``python -m benchmarks.studies.supergeo.hetero_iroas [draws]``: every window, design, measure, model and
    estimator, one line each to ``hetero_iroas_results/study.log`` as it finishes."""
    draws = int(argv[0]) if argv else 2000
    log = _log()
    log.info("cut\tmeasure\tmodel\tdesign\tgeos\testimator\ttarget\tbias\trmse\tsd\tcoverage\ttrimmed\tseconds")
    for cut in CUTS:
        geos, test, did, S, pre, pv = _window(cut)
        designs = _designs(cut, geos, pv)
        for measure, Z in (("levels", test), ("did", did)):
            for model, c in MODELS:
                theta = theta_uniform(len(geos), c, seed=cut) if model.startswith("uniform") else theta_size(pre, c)
                for name, groups in designs.items():
                    t0 = time.time()
                    out = simulate(groups, Z, S, theta, BUDGET, draws=draws, seed=cut)
                    n = sum(len(a) + len(b) for a, b in groups)
                    rows = [("ratio", summarize(out["empirical"], out["target"]), 0.0)]
                    for rule, t in out["trimmed"].items():
                        rows.append((f"tm {rule}", summarize(t["estimate"], out["target"], lower=t["lower"],
                                                             upper=t["upper"]), float(t["trimmed"].mean())))
                    for est, s, trimmed in rows:
                        log.info(f"{cut}\t{measure}\t{model}\t{name}\t{n}\t{est}\t{out['target']:.6f}\t"
                                 f"{s['bias']:.6f}\t{s['rmse']:.6f}\t{s['sd']:.6f}\t{s.get('coverage', float('nan')):.4f}"
                                 f"\t{trimmed:.3f}\t{time.time() - t0:.1f}")
                    for h in log.handlers:
                        h.flush()


if __name__ == "__main__":  # pragma: no cover - the study run
    main(sys.argv[1:])
