"""False positives and power of PANGEO's time-based test (``mlsynth/utils/pangeo_helpers/time_based.py``).

The test compares the pairs' weighted difference-in-differences contrast with the pairs' own movement over held-out
runs as long as the experiment. Two parts, each with a known truth.

``simulated``. K pairs' gaps, each AR(1) with unit variance, over T0 pre-periods (the last 30% held out) and an X-period
experiment. The scenarios change one thing at a time: the serial correlation, the pairs' noise and weights, a shock
shared across the pairs' gaps (each pair's side of it is its coin), drift (a random walk), noisier experiment periods,
and a one-off shock of three standard deviations to one half of one pair for the whole experiment. Per cell: how often
the test rejects with no effect, against ``alpha`` = 0.05; how often it rejects when the effect is the reported minimum
detectable effect, against 0.80; and the median of that effect over the estimate's true standard error. The sign-flip
test's rejection rate is beside it, from the library's own p-value rule.

``panels``. Two public panels in ``basedata``, no treatment anywhere: 45 stores' weekly sales (143 weeks) and GeoLift's
pre-test panel (40 markets, 90 days). At every start date, PANGEO's own design (pairs of single markets, the default
``ss_res`` objective, log outcomes) on 2K markets drawn at random, 8 draws; the experiment is the next X periods, whose
effect is zero. Every coin pattern is scored, so the rates carry no coin noise. Neighbouring start dates share most of
their periods, so the rates rest on far fewer independent experiments than there are rows. ``--drop`` leaves markets out.

Every cell and every start date is written as it finishes to ``time_based_results/``.

    python benchmarks/studies/supergeo/time_based.py simulated
    python benchmarks/studies/supergeo/time_based.py panels
    python benchmarks/studies/supergeo/time_based.py panels --drop "los angeles" "san antonio"
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

from mlsynth.utils.pangeo_helpers.time_based import (held_out_gaps, time_based_inference, time_based_mde,
                                                     window_noise)

ROOT = Path(__file__).resolve().parents[3]
RESULTS = Path(__file__).resolve().parent / "time_based_results"
ALPHA, POWER, FRAC_E = 0.05, 0.80, 0.7

SCENARIOS = {
    "independent": {},
    "ar 0.3": dict(rho=0.3),
    "ar 0.6": dict(rho=0.6),
    "ar 0.9": dict(rho=0.9),
    "unequal noise": dict(rho=0.3, spread=0.7),
    "unequal weights": dict(rho=0.3, weights=1.0),
    "shared shocks": dict(rho=0.3, shared=0.3),
    "drift": dict(rho=0.3, walk=0.15),
    "test 1.5x noisier": dict(rho=0.3, louder=1.5),
    "one pair shocked 3 sd": dict(rho=0.3, event=3.0),
}
HORIZONS = [(52, 4), (52, 8), (52, 12), (104, 4), (104, 8)]


def ar1(rng, shape, rho):
    z = rng.normal(size=shape)
    e = z.copy()
    for t in range(1, shape[-1]):
        e[..., t] = rho * e[..., t - 1] + np.sqrt(1 - rho ** 2) * z[..., t]
    return e


def flip_rejects(terms, signs):
    """The library's two-sided sign-flip rule on ``w_k d_k``, one row per draw."""
    return (np.abs(terms @ signs.T) >= np.abs(terms.sum(1))[:, None] - 1e-12).mean(1) <= ALPHA


def simulated_cell(job):
    name, K, T0, X, draws, seed = job
    s = dict(rho=0.0, spread=0.0, weights=0.0, shared=0.0, walk=0.0, louder=1.0, event=0.0) | SCENARIOS[name]
    rng = np.random.default_rng(seed)
    n = T0 + X
    g = ar1(rng, (draws, K, n), s["rho"]) * np.sqrt(1 - s["shared"])
    if s["shared"]:
        g = g + np.sqrt(s["shared"]) * ar1(rng, (draws, 1, n), s["rho"]) * rng.choice((-1.0, 1.0), (draws, K, 1))
    if s["spread"]:
        g = g * np.exp(s["spread"] * rng.normal(size=(draws, K, 1)))
    if s["walk"]:
        g = g + s["walk"] * np.cumsum(rng.normal(size=(draws, K, n)), axis=2)
    g[:, :, T0:] *= s["louder"]
    if s["event"]:
        g[:, 0, T0:] += s["event"] * rng.choice((-1.0, 1.0), (draws, 1))
    w = np.exp(s["weights"] * rng.normal(size=(draws, K)))
    w = w / w.sum(1, keepdims=True)
    n_B = T0 - int(round(FRAC_E * T0))
    terms = w * (g[:, :, T0:].mean(2) - g[:, :, :T0].mean(2))
    att = terms.sum(1)
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=K)))
    null, hit, mde, se = (np.empty(draws) for _ in range(4))
    for r in range(draws):
        noise = window_noise(g[r, :, :T0], w[r], n_B, X)
        m = time_based_mde(noise, alpha=ALPHA, power_target=POWER, baseline=1.0).mde_absolute
        null[r] = time_based_inference("p", att[r], noise, alpha=ALPHA).p_value <= ALPHA
        hit[r] = time_based_inference("p", att[r] + m, noise, alpha=ALPHA).p_value <= ALPHA
        mde[r], se[r] = m, noise.se
    return dict(scenario=name, pairs=K, pre=T0, post=X, runs=n_B // X, false_positives=null.mean(), power=hit.mean(),
                mde_over_sd=np.median(mde) / att.std(), se_over_sd=np.sqrt((se ** 2).mean()) / att.std(),
                sign_flip_false_positives=flip_rejects(terms, signs).mean(), draws=draws)


def load_panel(name, drop=()):
    if name == "store weekly sales":
        Y = pd.read_csv(ROOT / "basedata/walmart_weekly_sales.csv").pivot(index="store", columns="week", values="sales")
    else:
        Y = pd.read_csv(ROOT / "basedata/geolift_market_data.csv").pivot(index="location", columns="date", values="Y")
    missing = set(drop) - set(Y.index)
    if drop and name == "geolift daily" and missing:
        raise SystemExit(f"no market named {sorted(missing)}")
    return 100.0 * np.log(Y.loc[[u for u in Y.index if u not in set(drop)]].to_numpy(float))


def panel_start(job):
    from mlsynth import PANGEO

    name, T0, X, K, start, draws, drop = job
    Y = load_panel(name, drop)[:, start - T0:start + X]
    rng = np.random.default_rng([T0, X, K, start])
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=K)))
    rows = []
    for draw in range(draws):
        Z = Y[np.sort(rng.choice(len(Y), 2 * K, replace=False))]
        df = pd.DataFrame({"unit": np.repeat([f"u{i:02d}" for i in range(2 * K)], T0), "arm": "all",
                           "time": np.tile(np.arange(T0), 2 * K), "y": Z[:, :T0].ravel()})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = PANGEO({"df": df, "outcome": "y", "unitid": "unit", "time": "time", "arm": "arm",
                          "max_supergeo_size": 1, "display_graphs": False, "power_post_periods": [X],
                          "frac_E": FRAC_E, "refit_design": False}).fit()
        pairs = [p for d in res.arm_designs.values() for p in d.pairs]
        row = {u: i for i, u in enumerate(sorted(df["unit"].unique()))}
        gap = np.array([Z[row[p.treatment[0]]] - Z[row[p.control[0]]] for p in pairs])
        gaps, n_B = held_out_gaps(pairs)
        noise = window_noise(gaps, np.ones(K), n_B, X)
        point = res.power.program.points[0]
        assert abs(point.time_based.se - noise.se) <= 1e-12 * noise.se
        terms = signs * (gap[:, T0:].mean(1) - gap[:, :T0].mean(1)) / K
        att = terms.sum(1)
        m = point.time_based.mde_absolute
        rows.append(dict(
            panel=name, pairs=K, pre=T0, post=X, start=start, draw=draw, se=noise.se, df=noise.df, mde=m,
            sign_flip_mde=point.mde_absolute, rms_error=np.sqrt((att ** 2).mean()),
            false_positives=np.mean([time_based_inference("p", a, noise, alpha=ALPHA).p_value <= ALPHA for a in att]),
            power=np.mean([time_based_inference("p", a + m, noise, alpha=ALPHA).p_value <= ALPHA for a in att]),
            sign_flip_false_positives=flip_rejects(terms, signs).mean()))
    return pd.DataFrame(rows)


def run(jobs, fn, path, workers):
    """Each result appended to ``path`` as it arrives."""
    path.unlink(missing_ok=True)
    out = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, jobs)):
            r = pd.DataFrame([r]) if isinstance(r, dict) else r
            r.to_csv(path, mode="a", header=i == 0, index=False, float_format="%.6g")
            out.append(r)
    return pd.concat(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=["simulated", "panels"])
    ap.add_argument("--draws", type=int, default=None)
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args(argv)
    RESULTS.mkdir(exist_ok=True)
    if a.part == "simulated":
        jobs = [(s, K, T0, X, a.draws or 4000) for s in SCENARIOS for K in (1, 2, 3, 5, 10) for T0, X in HORIZONS]
        d = run([j + (i,) for i, j in enumerate(jobs)], simulated_cell, RESULTS / "simulated.csv", a.workers)
        d = d.sort_values(["scenario", "pre", "post", "pairs"])
        table = d.pivot(index=["scenario", "pre", "post"], columns="pairs",
                        values=["false_positives", "power", "mde_over_sd", "sign_flip_false_positives"])
        table = table.loc[list(SCENARIOS)]
    else:
        spec = [("store weekly sales", T0, 4) for T0 in (52, 104)] + [("geolift daily", 60, 7)]
        if a.drop:
            spec = spec[-1:]
        last = {"store weekly sales": 143, "geolift daily": 90}
        jobs = [(n, T0, X, K, o, a.draws or 8, tuple(a.drop)) for n, T0, X in spec for K in (3, 5, 10)
                for o in range(T0, last[n] - X + 1)]
        name = "panels_dropped.csv" if a.drop else "panels.csv"
        d = run(jobs, panel_start, RESULTS / name, a.workers)
        g = d.groupby(["panel", "pre", "post", "pairs"], sort=False)
        table = g.agg(false_positives=("false_positives", "mean"), power=("power", "mean"), mde=("mde", "median"),
                      sign_flip_mde=("sign_flip_mde", "median"),
                      sign_flip_false_positives=("sign_flip_false_positives", "mean"), starts=("start", "nunique"))
        table["worst_start"] = d.groupby(["panel", "pre", "post", "pairs", "start"]).false_positives.mean().groupby(
            ["panel", "pre", "post", "pairs"]).max()
        table = table.sort_index()
    text = table.round(3).to_string()
    (RESULTS / (("panels_dropped" if a.drop else a.part) + "_summary.txt")).write_text(text + "\n")
    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
