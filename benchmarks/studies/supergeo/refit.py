"""What ``refit_design`` and ``att_trend`` do to PANGEO's estimate, its tests and its minimum detectable effect.

Nothing is treated in any panel, so an estimate's distance from zero is its error. Every panel is fitted four ways: the
design made on every pre-period week or on the first 70% (``refit_design``), and the augmented DiD with and without a
time trend (``att_trend``). The pairs are supergeos of up to two markets, and the test period is 8 weeks.

Simulated panels (``make_seasonal_sales_panel``, 24 markets, 52 weeks), one thing added at a time:

  steady    two shared factors, independent from week to week
  seasons   and a yearly season, larger in some markets than in others
  walk      two shared factors that wander (random walks), no season
  drift     the simulator's defaults: wandering factors, seasons, and a straight-line trend of each market's own

``stores``: ``basedata/walmart_weekly_sales.csv``, 24 stores drawn at random from the 44 largest, log weekly sales
times 100, 104 weeks and then the next 8, at a start week drawn at random. Draws share stores and weeks, so they are far
fewer independent experiments than there are rows.

Per panel and setting: the augmented DiD's estimate and its sign-flip p-value; the difference-in-differences contrast
the time-based test uses, and that test's p-value; the standard errors behind the two minimum detectable effects
reported before the test; and the time-based standard error read from the returned design's own gaps over the last 30%
of the weeks, which it has seen. ``read`` prints two tables. The first has, by cell and setting:

  rmse_att, rmse_did    root mean square error of the estimate and of the contrast
  flip, time, time_own  how often each test rejects at 5%; the last with the returned design's own noise
  se_att                the standard error behind the reported effect, over ``rmse_att``
  se, se_own            the time-based standard errors, over ``rmse_did``
  power                 how often the time-based test rejects when the effect is the reported one, nominally 80%

The second has ratios of ``rmse_att``, each with a 95% bootstrap interval over the panels: the design made on every week
over the one made on the first 70%; the regression with a trend over the one without; the defaults over those before
them; and the trend chosen panel by panel, the setting with the smaller reported effect, over always and over never. The
intervals of ``stores`` resample start weeks, and are too short all the same: neighbouring starts share most weeks.

    python benchmarks/studies/supergeo/refit.py run --panels 400 --workers 4
    python benchmarks/studies/supergeo/refit.py read
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import warnings
from multiprocessing import Pool
from pathlib import Path

if __name__ == "__main__":                                # one thread per process in a run; an import changes nothing
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULTS = Path(__file__).resolve().parent / "refit_results" / "refit.jsonl"
MARKETS, SIZE, X, ALPHA = 24, 2, 8, 0.05
CELLS = {
    "steady": dict(factor="iid", season_amp=0.0, trend_sd=0.0),
    "seasons": dict(factor="iid", trend_sd=0.0),
    "walk": dict(season_amp=0.0, trend_sd=0.0),
    "drift": {},
    "stores": None,
}
SETTINGS = ("first+trend", "first", "every+trend", "every")


def store_start(seed):
    """The first week of a ``stores`` panel; 143 weeks leave 32 starts for 104 weeks and the next ``X``."""
    return int(np.random.default_rng([7, seed]).integers(0, 143 - 104 - X + 1))


def panel(cell, seed):
    """One panel with nothing treated: long, with ``post`` marking the last ``X`` weeks."""
    from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel

    if cell != "stores":
        d = make_seasonal_sales_panel(units_per_arm=MARKETS, arms=("A",), T=52, n_post=X, seed=seed, **CELLS[cell])
        return d.rename(columns={"post_col": "post"})
    Y = pd.read_csv(ROOT / "basedata/walmart_weekly_sales.csv").pivot(index="store", columns="week", values="sales")
    Y = 100.0 * np.log(Y.drop(index=Y.mean(axis=1).idxmin()).to_numpy(float))
    start = store_start(seed)
    rng = np.random.default_rng([7, seed, 1])
    Z = Y[np.sort(rng.choice(len(Y), MARKETS, replace=False))][:, start:start + 104 + X]
    n, T = Z.shape
    return pd.DataFrame({"unit": np.repeat([f"s{i:02d}" for i in range(n)], T), "arm": "A",
                         "time": np.tile(np.arange(T), n), "sales": Z.ravel(),
                         "post": np.tile((np.arange(T) >= T - X).astype(int), n)})


def short(x):
    """``x`` to eight significant digits, so that the results file stays small."""
    return float(f"{x:.8g}")


def one(job):
    from mlsynth import PANGEO
    from mlsynth.utils.pangeo_helpers.time_based import TimeBasedNoise, time_based_inference, window_noise

    cell, seed = job
    d = panel(cell, seed)
    row = {"cell": cell, "seed": seed}
    for refit, trend in itertools.product((False, True), repeat=2):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = PANGEO({"df": d, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time",
                          "post_col": "post", "display_graphs": False, "max_supergeo_size": SIZE,
                          "power_post_periods": [X], "refit_design": refit, "att_trend": trend,
                          "assignment_seed": seed}).fit()
        eff, point = res.effects, res.power.program.points[0]
        pairs = [p for a in res.arm_designs.values() for p in a.pairs]
        judged = [p for a in res.held_out_designs.values() for p in a.pairs]
        gaps = np.vstack([p.treatment_mean - p.control_mean for p in pairs])
        own = window_noise(gaps, np.array([len(p.treatment) + len(p.control) for p in pairs], float),
                           judged[0].ratio_resid.size, X)
        did, time = eff.randomization["program"], eff.time_based["program"]
        noise = TimeBasedNoise(time.se, time.df, time.windows, time.independent_windows)
        at_mde = time_based_inference("p", did.att + point.time_based.mde_absolute, noise, alpha=ALPHA)
        row[f"{'every' if refit else 'first'}{'+trend' if trend else ''}"] = dict(
            att=short(eff.program.att), did=short(did.att), flip_p=short(eff.program.p_value),
            time_p=short(time.p_value), time_se=short(time.se), mde_se=short(point.se), own_se=short(own.se),
            own_p=short(time_based_inference("p", did.att, own, alpha=ALPHA).p_value),
            found=bool(at_mde.p_value <= ALPHA), pairs=len(pairs))
    return row


def table(rows):
    """One row per cell and setting (module docstring)."""
    out = []
    for cell, group in itertools.groupby(sorted(rows, key=lambda r: (list(CELLS).index(r["cell"]), r["seed"])),
                                         key=lambda r: r["cell"]):
        group = list(group)
        for setting in SETTINGS:
            v = pd.DataFrame([r[setting] for r in group])
            rms = {k: np.sqrt((v[k] ** 2).mean()) for k in ("att", "did", "mde_se", "time_se", "own_se")}
            out.append(dict(
                cell=cell, setting=setting, panels=len(v), rmse_att=rms["att"], rmse_did=rms["did"],
                flip=(v["flip_p"] <= ALPHA).mean(), time=(v["time_p"] <= ALPHA).mean(),
                time_own=(v["own_p"] <= ALPHA).mean(), se_att=rms["mde_se"] / rms["att"],
                se=rms["time_se"] / rms["did"], se_own=rms["own_se"] / rms["did"], power=v["found"].mean()))
    return pd.DataFrame(out)


def ratio(top, bottom, cluster, draws=2000):
    """Root mean square of ``top`` over that of ``bottom``, and its 95% bootstrap interval over whole clusters."""
    ids, at = np.unique(cluster, return_inverse=True)
    sums = np.stack([np.bincount(at, np.asarray(v) ** 2, ids.size) for v in (top, bottom)])
    picks = np.random.default_rng(0).integers(0, ids.size, (draws, ids.size))
    drawn = sums[:, picks].sum(axis=2)
    return np.sqrt(sums[0].sum() / sums[1].sum()), *np.quantile(np.sqrt(drawn[0] / drawn[1]), [0.025, 0.975])


def ratios(rows):
    """The second table (module docstring)."""
    out = []
    for cell in CELLS:
        group = [r for r in rows if r["cell"] == cell]
        if not group:
            continue
        cluster = [store_start(r["seed"]) if cell == "stores" else r["seed"] for r in group]
        att = {s: np.array([r[s]["att"] for r in group]) for s in SETTINGS}
        se = {s: np.array([r[s]["mde_se"] for r in group]) for s in SETTINGS}
        att["chosen"] = np.where(se["every+trend"] < se["every"], att["every+trend"], att["every"])
        for name, top, bottom in (("every week / first 70%, no trend", "every", "first"),
                                  ("every week / first 70%, trend", "every+trend", "first+trend"),
                                  ("trend / no trend, every week", "every+trend", "every"),
                                  ("trend / no trend, first 70%", "first+trend", "first"),
                                  ("defaults now / before", "every", "first+trend"),
                                  ("trend chosen / no trend, every week", "chosen", "every"),
                                  ("trend chosen / trend, every week", "chosen", "every+trend")):
            value, lo, hi = ratio(att[top], att[bottom], cluster)
            out.append(dict(cell=cell, ratio=name, value=value, lo=lo, hi=hi))
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=["run", "read"])
    ap.add_argument("--panels", type=int, default=400)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--cells", nargs="*", default=list(CELLS), choices=list(CELLS))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, default=RESULTS)
    a = ap.parse_args(argv)
    if a.part == "run":
        a.out.parent.mkdir(parents=True, exist_ok=True)
        jobs = [(c, s) for c in a.cells for s in range(a.first, a.first + a.panels)]
        with Pool(a.workers) as pool, open(a.out, "a") as f:
            for row in pool.imap_unordered(one, jobs, chunksize=4):
                f.write(json.dumps(row) + "\n")
                f.flush()
    rows = [json.loads(line) for line in open(a.out)]
    for shown in (table(rows), ratios(rows)):
        print(shown.to_string(index=False, float_format=lambda x: f"{x:.3f}"), end="\n\n")


if __name__ == "__main__":
    main()
