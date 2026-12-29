"""How large is the estimate beside the largest gap seen before the test when there is no effect, and when there is one?

Halves of at most two markets, 52 weeks and an 8-week test, on panels where nothing is treated. ``simulated`` is 48
markets of ``make_seasonal_sales_panel`` at its defaults and ``noisier`` the same with stationary common factors and
four times the noise of each market's own, 40 panels each. ``stores`` is the 45 Walmart stores of
``basedata/walmart_weekly_sales.csv``, the first week moved on by 9 from one of 10 panels to the next. Each panel is
designed once; the coins of the design returned and of the design the held-out weeks judged are then dealt 1,000 times,
each deal giving one test:

  no effect   the share of tests whose ``times_largest_gap`` is above 1, 2 and 3, and its 95th percentile
  effect      the median of ``times_largest_gap`` when every treated market moves by 1, 2 and 3 times the minimum
              detectable effect the design reported

    python benchmarks/studies/supergeo/sensitivity.py run --workers 4
    python benchmarks/studies/supergeo/sensitivity.py read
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
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "sensitivity_results" / "sensitivity.jsonl"
STORES = HERE.parents[2] / "basedata" / "walmart_weekly_sales.csv"
KINDS, T0, X, DEALS = {"simulated": 40, "noisier": 40, "stores": 10}, 52, 8, 1000


def _panel(kind, i):
    if kind != "stores":
        from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
        how = {} if kind == "simulated" else dict(factor="ar1", noise=0.2)
        d = make_seasonal_sales_panel(units_per_arm=48, arms=("A",), T=T0 + X, seed=i, **how)
        return d.assign(week=d["time"].rank(method="dense").astype(int))
    d = pd.read_csv(STORES).rename(columns={"store": "unit"}).assign(arm="A")
    d["week"] = d["week"] - 9 * i
    return d[d["week"].between(1, T0 + X)]


def _contrasts(designs, wide):
    """Every pair's gap less its mean before the test, on every week, and the pairs' weights."""
    pairs = designs["A"].pairs
    gaps = np.array([(wide.loc[p.treatment].mean() - wide.loc[p.control].mean()).to_numpy() for p in pairs])
    w = np.array([len(p.treatment) + len(p.control) for p in pairs], dtype=float)
    return gaps, w / w.sum()


def one(job):
    kind, i = job
    warnings.simplefilter("ignore")
    from mlsynth import PANGEO
    from mlsynth.utils.pangeo_helpers.sensitivity import drift_sensitivity
    d = _panel(kind, i)
    wide = d.pivot(index="unit", columns="week", values="sales")
    res = PANGEO(dict(df=d[d["week"] <= T0], outcome="sales", arm="arm", unitid="unit", time="week",
                      max_supergeo_size=2, display_graphs=False, power_post_periods=[X])).fit()
    g, w = _contrasts(res.arm_designs, wide)
    h, v = _contrasts(res.held_out_designs, wide)
    moved = w * (g[:, T0:].mean(axis=1) - g[:, :T0].mean(axis=1))
    mde, n_B = res.power.program.points[0].mde_absolute, res.validation.n_holdout
    rng = np.random.default_rng(i)
    times = {k: [] for k in range(4)}
    for _ in range(DEALS):
        noise = float(rng.choice([-1.0, 1.0], len(g)) @ moved)
        before = rng.choice([-1.0, 1.0], len(h))[:, None] * h[:, :T0]
        for k in times:
            times[k].append(drift_sensitivity("program", noise + k * mde, before, v, n_B, X).times_largest_gap)
    none = np.array(times[0])
    return dict(kind=kind, i=i, pairs=len(g), above=[float(np.mean(none > c)) for c in (1, 2, 3)],
                none=np.quantile(none, np.linspace(0, 1, 101)).tolist(),
                effect=[float(np.median(times[k])) for k in (1, 2, 3)])


def run(workers):
    RESULTS.parent.mkdir(exist_ok=True)
    with Pool(workers) as pool:
        rows = pool.map(one, [(kind, i) for kind, n in KINDS.items() for i in range(n)], chunksize=1)
    RESULTS.write_text("".join(json.dumps(r) + "\n" for r in rows))


def read():
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines()]
    for kind in KINDS:
        r = [x for x in rows if x["kind"] == kind]
        above, effect = (np.array([x[k] for x in r]) for k in ("above", "effect"))
        print(f"\n{kind}: {len(r)} panels of {r[0]['pairs']} pairs, {DEALS} deals of the coins each")
        print("  no effect, share above 1, 2, 3: " + ", ".join(f"{100 * x:.0f}%" for x in above.mean(axis=0))
              + f"; 95th percentile {np.quantile(np.concatenate([x['none'] for x in r]), 0.95):.1f}")
        print("  median at 1, 2, 3 times the minimum detectable effect: "
              + ", ".join(f"{x:.1f}" for x in np.median(effect, axis=0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "read"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.workers) if a.what == "run" else read()
