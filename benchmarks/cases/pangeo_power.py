"""Path C, design calibration: PANGEO's minimum detectable return on spend, its closed form against the
randomization, on public data.

PANGEO's power analysis states each minimum detectable effect as a minimum detectable incremental return on ad
spend (iROAS) when given a budget (``power_budget``; ``docs/pangeo.rst``, "Power and the minimum detectable
effect"). The reported iROAS is the ratio ``A / C`` of the pairs' weighted difference-in-differences contrasts of
the outcome and of spend (``results.effects.ratio``). A budget ``B`` spent over ``X`` periods on the treated geos
makes ``C = B g / X``, with ``g`` a constant of the frozen design (``spend_per_budget``), and under a common return
``theta`` the estimate's error is ``sum_k w_k d_k / C``, ``d_k`` pair ``k``'s contrast without treatment. Over the
fair coins, which only flip the signs of the ``d_k``, its spread is ``sqrt(sum_k w_k^2 d_k^2) / C``: the supergeo
paper's eq. (3), Var = sum_k D_k^2 / B^2 (Chen, Doudchenko, Jiang, Stein and Ying 2023, arXiv:2301.12044v1,
section 2, p. 8, under a common return and a fixed budget, Assumptions 1 to 3), in this estimator's units. The
power analysis predicts that spread before the test from the pairs' held-out residuals.

Data: google/trimmed_match's ``example_data_for_design.csv`` (Apache 2.0), 174 geos over 364 days of 2020, read
from the pinned clone (``benchmarks/reference/clone_trimmed_match.py``, commit
0be855234ee3a589eaddc8b945e2a0d924ad8791) and summed to 52 weeks. PANGEO designs pairs (``max_supergeo_size=1``,
87 pairs) on the weeks before a cut-off; the four weeks after it are the test window. The cut-off at week 48 makes
the test window 2020-12-02 to 2020-12-29, the evaluation window of the package's design colab. Budget 300000, the
colab's.

What ``run()`` checks:

1. The algebra, through the library. On the colab's window, for coin seeds 0 to 7, the treated geos receive the
   budget evenly (seeds 0-3 a heavy-up, spend rising from 0; seeds 4-7 a go-dark, spend falling to 0) and their
   response moves by ``theta = 2`` times the change. PANGEO is fitted with ``post_col`` and ``spend_col``. Its
   reported spend contrast equals ``B g / X`` with ``g`` from the same fit's power analysis, and its iROAS error
   equals ``sum_k w_k d_k / C`` with ``d_k`` computed here from the untreated panel. Both to rounding.
2. The calibration, on rolling windows. For cut-offs at weeks 20, 22, ..., 48 PANGEO is refitted on the weeks
   before and its predicted spread (``mde_iroas`` over the point's ``ratio_multiplier``) is set against the exact
   spread over the coins on the next four weeks, ``sqrt(sum w^2 d^2) / C``. The prediction comes from the pairs'
   held-out residuals of plain difference-in-differences, the ratio's own contrast, whatever ``att_augment`` and
   ``att_trend`` set for the ATT. The realized spread is 1.226 times the predicted one, pooled over the 15 windows
   (root mean square of each), and 1.133 at the median window. Single windows range from 0.68 to 5.1: three of
   the 87 pairs carry 99% of ``sum d_k^2`` on the colab's window, so a window's spread rests on a few pairs. The
   pooled ratio is checked to lie in [2/3, 3/2]. The band has power: without the serial-correlation correction
   (independent periods) the pooled ratio would be 2.32, outside it, and reading the budget per period would move
   it by a factor of 4. This case first ran with the prediction taken from the ATT model's noise (augmented
   difference-in-differences with a trend, by default): pooled 1.296, and single windows up to 2.5 times off the
   plain model's. The library now takes the ratio's own noise.

Measured values are pinned: the case is deterministic (no draws beyond the seeded coins; the pairs have a closed
form). Tolerances: 1e-9 on the algebra, which holds in exact arithmetic and is met to about 1e-13; 2e-3 on the
calibration ratios, which absorbs a different BLAS in the least-squares fits behind the held-out residuals.

Beside the check, recorded without a tolerance (``reference_table()``, live, skipping without the reference
environment of ``benchmarks/reference/trimmed_match/install.sh``): google/trimmed_match's own power analysis,
``report_candidate_designs`` and ``MatchedPairsRMSE`` (``benchmarks/reference/trimmed_match/power.py``), on
PANGEO's pairs and on the package's example pairs, go-dark and heavy-up, at the colab's budgets and 200
simulations. The reference scores Trimmed Match on the evaluation window's levels, so its RMSE and PANGEO's spread
measure different estimators; ``docs/replications/pangeo_power.rst`` sets them side by side and accounts for the
gap. Eq. (3) on the window's levels matches the reference's untrimmed RMSE to 1.5%.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.compare import BenchmarkSkipped

_ROOT = Path(__file__).resolve().parents[2]
_REF = _ROOT / "benchmarks" / "reference" / "trimmed_match"
X = 4                                  # test window, weeks
BUDGET = 300000.0                      # the design colab's budget
THETA = 2.0                            # injected common return
SEEDS = tuple(range(8))                # coin seeds; 0-3 heavy-up, 4-7 go-dark
CUTS = tuple(range(20, 49, 2))         # rolling cut-offs; 48 is the colab's evaluation window
COLAB_CUT = 48
BAND = (2.0 / 3.0, 1.5)
_cache: dict = {}


def _weekly() -> pd.DataFrame:
    """The design data summed to weeks: one row per geo and week, weeks 0 to 51 (week 48 starts 2020-12-02)."""
    if "weekly" not in _cache:
        from benchmarks.reference.clone_trimmed_match import ensure_clone

        clone = ensure_clone()                     # skips without git or network
        d = pd.read_csv(clone / "trimmed_match" / "example_datasets" / "example_data_for_design.csv",
                        parse_dates=["date"])
        d["week"] = (d["date"] - d["date"].min()).dt.days // 7
        w = d.groupby(["geo", "week"], as_index=False)["response"].sum()
        w["arm"] = "A"
        _cache["weekly"] = w
    return _cache["weekly"]


def _fit(df: pd.DataFrame, **extra):
    """PANGEO pairs on ``df`` with the power analysis at the test window's length and the budget. ``refit_design=False``
    returns the pairs the power analysis read: the case sets a prediction against those same pairs' spread."""
    from mlsynth import PANGEO

    cfg = dict(df=df, outcome="response", unitid="geo", time="week", arm="arm", max_supergeo_size=1,
               compute_power=True, power_post_periods=[X], power_budget=BUDGET, display_graphs=False,
               refit_design=False)
    cfg.update(extra)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO(cfg).fit()


def _contrasts(Y: pd.DataFrame, pairs, cut: int) -> np.ndarray:
    """Each pair's difference-in-differences contrast of the untreated response, treated half minus control half:
    mean over the four weeks from ``cut`` minus mean over the weeks before it."""
    pre = Y.index < cut
    post = (Y.index >= cut) & (Y.index < cut + X)

    def change(units):
        y = Y[list(units)].mean(axis=1)
        return y[post].mean() - y[pre].mean()

    return np.array([change(p.treatment) - change(p.control) for p in pairs])


def _spread(res, Y: pd.DataFrame, cut: int):
    """(predicted, exact) spread of the iROAS estimate over the coins, for the fit ``res`` and the window at
    ``cut``. Pairs weigh equally (no weight_col)."""
    curve = res.power.program
    pt = next(p for p in curve.points if p.post_periods == X)
    predicted = pt.mde_iroas / pt.ratio_multiplier
    pairs = res.arm_designs["A"].pairs
    w = np.full(len(pairs), 1.0 / len(pairs))
    C = BUDGET * curve.spend_per_budget / X
    exact = float(np.sqrt(np.sum((w * _contrasts(Y, pairs, cut)) ** 2)) / C)
    return predicted, exact, res


def _f(n: int, rho: float) -> float:
    """Variance factor of the mean of n AR(1) periods (docs/pangeo.rst, the power section)."""
    k = np.arange(1, n)
    return (1.0 + 2.0 * float(np.sum((1.0 - k / n) * rho ** k))) / n


def _algebra(W: pd.DataFrame, Y: pd.DataFrame):
    """Max over the seeds of the error identity's residual (relative to the exact spread) and of the spend
    contrast's relative departure from B g / X."""
    err, den = [], []
    for seed in SEEDS:
        go_dark = seed >= 4
        design = _fit(W[W.week < COLAB_CUT], assignment_seed=seed, compute_power=False, power_budget=None)
        treated = {g for g, a in design.assignment.items() if a == "treatment"}
        delta = BUDGET / (len(treated) * X)        # each treated geo's change per week
        df = W[W.week < COLAB_CUT + X].copy()
        post = (df.week >= COLAB_CUT).astype(int)
        hit = (post == 1) & df.geo.isin(treated)
        df["post"] = post
        if go_dark:                                # business as usual delta everywhere; treated geos go to 0
            df["spend"] = np.where(hit, 0.0, delta)
            df["response"] = df.response - THETA * delta * hit
        else:                                      # heavy-up from 0
            df["spend"] = np.where(hit, delta, 0.0)
            df["response"] = df.response + THETA * delta * hit
        res = _fit(df, assignment_seed=seed, post_col="post", spend_col="spend")
        assert {g for g, a in res.assignment.items() if a == "treatment"} == treated, "design moved with post rows"
        ratio = res.effects.ratio["program"]
        C = BUDGET * res.power.program.spend_per_budget / X
        den.append(abs(abs(ratio.incremental_spend) - C) / C)
        pairs = res.arm_designs["A"].pairs
        w = np.full(len(pairs), 1.0 / len(pairs))
        d = _contrasts(Y, pairs, COLAB_CUT)
        signed_C = -C if go_dark else C
        spread = float(np.sqrt(np.sum((w * d) ** 2)) / C)
        err.append(abs((ratio.iroas - THETA) - float(w @ d) / signed_C) / spread)
    return max(err), max(den)


def _calibration(W: pd.DataFrame, Y: pd.DataFrame):
    """Per cut-off: (predicted, exact, predicted with independent periods)."""
    rows = []
    for cut in CUTS:
        predicted, exact, res = _spread(_fit(W[W.week < cut]), Y, cut)
        rho = res.power.ratio_serial_correlation              # the correlation behind mde_iroas
        iid = predicted * np.sqrt((1.0 / X + 1.0 / cut) / (_f(X, rho) + _f(cut, rho)))
        rows.append((predicted, exact, iid))
    return np.array(rows)


def _pooled(num: np.ndarray, den: np.ndarray) -> float:
    return float(np.sqrt(np.mean(num ** 2)) / np.sqrt(np.mean(den ** 2)))


def run() -> dict:
    W = _weekly()
    Y = W.pivot(index="week", columns="geo", values="response")
    alg_err, den_err = _algebra(W, Y)
    cal = _calibration(W, Y)
    pooled = _pooled(cal[:, 1], cal[:, 0])
    colab = CUTS.index(COLAB_CUT)
    return {
        "algebra_max_rel_err": alg_err,
        "spend_contrast_max_rel_err": den_err,
        "pooled_ratio": pooled,
        "pooled_ratio_in_band": float(BAND[0] <= pooled <= BAND[1]),
        "median_ratio": float(np.median(cal[:, 1] / cal[:, 0])),
        "pooled_ratio_without_serial_correlation": _pooled(cal[:, 1], cal[:, 2]),
        "colab_window_predicted": float(cal[colab, 0]),
        "colab_window_exact": float(cal[colab, 1]),
    }


def reference_table() -> list:
    """google/trimmed_match's power analysis beside PANGEO's, on the colab's window: recorded, not checked.

    Rows: per pairing (PANGEO's at the week-48 cut-off, and the package's example pairs), treatment type and
    budget, the reference's RMSE at the colab's maximum trim rate (0.10) and with no trimming, eq. (3) on the
    window's levels (``sqrt(sum D_k^2) / B``, D_k the pair's level difference over the window) and, for PANGEO's
    pairs, PANGEO's predicted and exact spread of its ratio and the RMSE of Trimmed Match on its
    difference-in-differences contrasts over the reference's 200 coin draws. Skips without the reference
    environment."""
    from mlsynth.utils.pangeo_helpers.trimmed_match import fit_trimmed_match

    W = _weekly()
    Y = W.pivot(index="week", columns="geo", values="response")
    res = _fit(W[W.week < COLAB_CUT])
    predicted, exact, _ = _spread(res, Y, COLAB_CUT)
    pairs = res.arm_designs["A"].pairs
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pairings.json"
        path.write_text(json.dumps({"pangeo": [[int(p.treatment[0]), int(p.control[0])] for p in pairs]}))
        out = subprocess.run(["bash", str(_REF / "run.sh"), "power.py", str(path)], capture_output=True, text=True)
    if out.returncode == 3:
        raise BenchmarkSkipped(out.stderr.strip())
    if out.returncode != 0:
        raise RuntimeError(f"trimmed_match reference failed: {out.stderr.strip()[-500:]}")
    ref = json.loads(out.stdout)
    window = Y.loc[COLAB_CUT:COLAB_CUT + X - 1].sum()
    d = _contrasts(Y, pairs, COLAB_CUT)
    trimmed = []
    for b in (300000.0, 125000.0):
        est = []
        for i in range(200):                       # the reference's coins: seed i, uniform(-1, 1) > 0
            np.random.seed(i)
            s = np.where(np.random.uniform(-1.0, 1.0, len(pairs)) > 0, 1.0, -1.0)
            est.append(fit_trimmed_match(s * d, np.full(len(pairs), b / (len(pairs) * X)), level=0.80,
                                         max_trim_rate=0.10, rule="reference").estimate)
        trimmed.append((b, float(np.sqrt(np.mean(np.square(est))))))
    rows = []
    for r in ref["rows"]:
        D = np.array([window[a] - window[b] for a, b in ref["pairings"][r["pairing"]]])
        row = {**r, "eq3_levels": float(np.sqrt(np.sum(D ** 2)) / r["budget"])}
        if r["pairing"] == "pangeo":
            scale = BUDGET / r["budget"]
            row.update(pangeo_predicted=predicted * scale, pangeo_exact=exact * scale,
                       pangeo_trimmed_match_rmse=dict(trimmed)[r["budget"]])
        rows.append(row)
    return rows


# Path C on public data (deterministic: closed-form pairs, seeded coins). The algebra to 1e-9 (exact in exact
# arithmetic); the calibration ratios to 2e-3, which absorbs BLAS differences in the held-out least-squares fits;
# the band [2/3, 3/2] for the pooled ratio is the stated agreement, and dropping the serial-correlation correction
# leaves it (2.32).
EXPECTED = {
    "algebra_max_rel_err": (0.0, 1e-9),
    "spend_contrast_max_rel_err": (0.0, 1e-9),
    "pooled_ratio": (1.2257, 2e-3),
    "pooled_ratio_in_band": (1.0, 0.0),
    "median_ratio": (1.1327, 2e-3),
    "pooled_ratio_without_serial_correlation": (2.3185, 2e-3),
    "colab_window_predicted": (2.0357, 2e-3),
    "colab_window_exact": (1.8770, 2e-3),
}


if __name__ == "__main__":                         # pragma: no cover - prints the recorded table
    print(json.dumps(reference_table(), indent=1))
