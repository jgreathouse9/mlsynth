"""What treating one supergeo in three costs in precision and saves in spend, against pairs on the same markets.

Chen, Doudchenko, Jiang, Stein and Ying (2023, arXiv:2301.12044v1, section 5) propose groups of three supergeos with one
treated as the way to spend on fewer markets, and expect the saving to outweigh the power lost. This study measures both
sides on simulated sales. Each panel (``make_seasonal_sales_panel``: markets of one arm, 60 weeks, a random-walk or an
AR(1) common factor) is designed on its first 42 weeks and read on the last 18. Four designs share the markets: pairs and
groups of three, with supergeos of one market and of at most two. The estimate is the difference in differences, and its
standard error is exact: the variance over the design's own lottery, in closed form, with no effect in the data, as a
percent of the markets' mean sales.

A group with changes x_1, ..., x_r (the supergeos' later mean less their earlier one) and weight share w has variance
w^2 r / (r - 1)^2 sum_j (x_j - xbar)^2 over which supergeo is treated: (x_1 - x_2)^2 w^2 for a pair. Groups are drawn
independently, so the design's variance is the sum. The minimum detectable effect is that standard error times the
library's multiplier at 5% and 80% (``power._flip_multiplier``).

    python benchmarks/studies/supergeo/one_of_three.py --family rw --seeds 0 1 2 3 4

One line a design, kept in ``one_of_three_results/``; ``--summary FILE...`` prints the medians over the panels of those logs.
"""
import argparse
import json
import time

import numpy as np

from mlsynth.utils.pangeo_helpers import power
from mlsynth.utils.pangeo_helpers.pipeline import run_pangeo
from mlsynth.utils.pangeo_helpers.setup import prepare_pangeo_inputs
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.triplet_design import run_triplets

T, PRE = 60, 42
DESIGNS = (("pairs", 1), ("pairs", 2), ("three", 1), ("three", 2))


def standard_error(design, before, after):
    """The exact standard error of the difference in differences over the lottery, and the mean treated share of sales."""
    change = after.mean(axis=1) - before.mean(axis=1)
    n, var = len(change), 0.0
    for p in design.pairs:
        sides = [p.treatment, *(p.controls or [p.control])]
        x = np.array([change.loc[s].mean() for s in sides])
        r, w = len(sides), sum(map(len, sides)) / n
        var += w ** 2 * r / (r - 1) ** 2 * float(((x - x.mean()) ** 2).sum())
    return var ** 0.5, 1.0 / len(sides)


def run(family, seed, n):
    d = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=T, seed=seed, factor=family)
    weeks = sorted(d["time"].unique())
    wide = d.pivot(index="unit", columns="time", values="sales")
    before, after = wide[weeks[:PRE]], wide[weeks[PRE:]]
    inputs = prepare_pangeo_inputs(df=d[d["time"].isin(weeks[:PRE])], outcome="sales", arm="arm", unitid="unit",
                                   time="time")
    for kind, q in DESIGNS:
        t0 = time.perf_counter()
        if kind == "pairs":
            r = run_pangeo(inputs, max_supergeo_size=q, compute_power=False)
        else:
            r = run_triplets(inputs, max_supergeo_size=q, min_pairs=1 if q == 1 else n // 5, compute_power=False)
        a = r.arm_designs["A"]
        se, share = standard_error(a, before, after)
        k = len(a.pairs)
        m = power._flip_multiplier(k, 0.05, 0.8, np.ones(k), 1.0, 2 if kind == "pairs" else 3)
        level = float(before.to_numpy().mean())
        report = r.mip_reports.get("A")
        print(json.dumps({"family": family, "seed": seed, "n": n, "kind": kind, "q": q, "groups": k,
                          "status": "optimal" if report is None else report.status,
                          "gap": 0.0 if report is None else report.proven_gap, "share": share,
                          "se": 100 * se / level, "mde": 100 * m * se / level,
                          "seconds": round(time.perf_counter() - t0, 2)}), flush=True)


def summary(paths):
    rows = [json.loads(line) for p in paths for line in open(p)]
    for family in sorted({r["family"] for r in rows}):
        for n in sorted({r["n"] for r in rows}):
            for kind, q in DESIGNS:
                x = [r for r in rows if (r["family"], r["n"], r["kind"], r["q"]) == (family, n, kind, q)]
                if x:
                    med = {f: float(np.median([r[f] for r in x])) for f in ("groups", "share", "se", "mde", "seconds")}
                    print(f"{family:3s} n={n:3d} {kind} q={q}: panels {len(x)}, groups {med['groups']:.0f}, treated "
                          f"{med['share']:.2f}, standard error {med['se']:.2f}%, detectable effect {med['mde']:.2f}%, "
                          f"optimal {sum(r['status'] == 'optimal' for r in x)}/{len(x)}, {med['seconds']:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("rw", "ar1"), default="rw")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--markets", type=int, default=60)
    ap.add_argument("--summary", nargs="+")
    args = ap.parse_args()
    if args.summary:
        summary(args.summary)
    else:
        for s in args.seeds:
            run(args.family, s, args.markets)
