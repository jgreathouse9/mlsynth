"""What a failure of parallel trends does to PANGEO's estimate and its two tests, and what a pre-trend check would see.

48 markets of ``make_seasonal_sales_panel``, pairs of halves of at most two markets, 52 weeks and an 8-week test in
which nothing is treated, so every estimate is error. Four kinds of panel:

  alike   no trend of a market's own (``trend_sd=0``) and stationary common factors
  noisy   as ``alike``, with four times the week-to-week noise (``noise=0.2``)
  trends  each market on its own trend, five times the generator's default (``trend_sd=0.05``)
  shock   as ``alike``, and sales fall by 20% in a quarter of the markets, drawn at random, on the day the test starts

Each panel is designed once per seed of the coins, so the groups are the same and only the treated halves change. Per
kind, over every panel and seed:

  average   the mean error, in percent of average sales, and its standard error over the panels
  typical   the root mean square error, in percent of average sales
  coins     how often the sign-flip test at 5% rejects
  time      how often the time-based test at 5% rejects
  screen    the root mean square error of the quarter of each panel's tosses whose two sides ran least parallel before
            the test, over that of the quarter whose sides ran most parallel

    python benchmarks/studies/supergeo/parallel_trends.py run --workers 4
    python benchmarks/studies/supergeo/parallel_trends.py read
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from multiprocessing import Pool
from pathlib import Path

if __name__ == "__main__":                                # one thread per process in a run; an import changes nothing
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(_v, "1")

import numpy as np

RESULTS = Path(__file__).resolve().parent / "parallel_trends_results" / "parallel_trends.jsonl"
KINDS, PANELS, SEEDS, T0, X = ("alike", "noisy", "trends", "shock"), 24, 24, 52, 8


def one(job):
    kind, i = job
    warnings.simplefilter("ignore")
    from mlsynth import PANGEO
    from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
    d = make_seasonal_sales_panel(units_per_arm=48, arms=("A",), T=T0 + X, seed=i, factor="ar1",
                                  trend_sd=0.05 if kind == "trends" else 0.0,
                                  noise=0.2 if kind == "noisy" else 0.05)
    week = d["time"].rank(method="dense").astype(int)
    d["post"] = (week > T0).astype(int)
    if kind == "shock":
        hit = np.random.default_rng(i).choice(sorted(d["unit"].unique()), 12, replace=False)
        d.loc[(d["post"] == 1) & d["unit"].isin(hit), "sales"] *= 0.8
    level, wide = d["sales"].mean(), d[d["post"] == 0].pivot(index="unit", columns="time", values="sales")
    rows = []
    for seed in range(SEEDS):
        r = PANGEO(dict(df=d, outcome="sales", arm="arm", unitid="unit", time="time", post_col="post",
                        max_supergeo_size=2, display_graphs=False, compute_power=False, assignment_seed=seed)).fit()
        a = r.arm_designs["A"]
        gap = wide.loc[a.treatment_units].mean() - wide.loc[a.control_units].mean()
        row = dict(error=100 * r.effects.program.att / level, coins=r.effects.program.p_value,
                   time=r.effects.time_based["program"].p_value, before=gap.std())
        rows.append({k: round(float(v), 6) for k, v in row.items()})
    return dict(kind=kind, i=i, tosses=rows)


def run(workers):
    RESULTS.parent.mkdir(exist_ok=True)
    with Pool(workers) as pool:
        rows = pool.map(one, [(kind, i) for kind in KINDS for i in range(PANELS)], chunksize=1)
    RESULTS.write_text("".join(json.dumps(r) + "\n" for r in rows))


def read():
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines()]
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
    for kind in KINDS:
        panels = [x["tosses"] for x in rows if x["kind"] == kind]
        col = {k: np.array([[t[k] for t in p] for p in panels]) for k in ("error", "coins", "time", "before")}
        order, q = np.argsort(col["before"], axis=1), col["before"].shape[1] // 4
        best, worst = (np.take_along_axis(col["error"], o, axis=1) for o in (order[:, :q], order[:, -q:]))
        means = col["error"].mean(axis=1)
        print(f"{kind:7s} {len(panels)} panels, {col['error'].shape[1]} tosses each:  average {means.mean():+.2f}% (se "
              f"{means.std(ddof=1) / len(means) ** 0.5:.2f})  typical {rms(col['error']):.2f}%  coins "
              f"{100 * np.mean(col['coins'] < 0.05):.1f}%  time {100 * np.mean(col['time'] < 0.05):.1f}%  screen "
              f"{rms(worst) / rms(best):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "read"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.workers) if a.what == "run" else read()
