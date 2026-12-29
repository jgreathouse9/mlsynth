"""How parallel a design's groups are on weeks it read, on weeks it did not, and on the weeks that came after.

Designs with halves of at most two markets, on panels where nothing is treated. ``simulated`` is 48 markets of
``make_seasonal_sales_panel`` at its defaults, 52 weeks and 16 more, one design a panel; ``noisier`` is the same with
stationary common factors and four times the noise of each market's own. ``stores`` is the 45 Walmart stores of
``basedata/walmart_weekly_sales.csv``: 80 weeks and 24 more, with the first week moved on by 5 from one design to the
next. Every number is on windows as long as the held-out one and pooled over the groups. Per design:

  read       the judged design's groups, over every such window among the weeks it read
  held out   the same groups on the last 30% of the weeks, which that design did not read
  after      the returned design's groups on the weeks after the design

and for each both R^2 and the gap left: the groups' gap variance over what groups of the same sizes with markets drawn
at random have on the same weeks. ``random`` is the R^2 of those random groups on the held-out weeks.

    python benchmarks/studies/supergeo/held_out_parallelism.py run --workers 4
    python benchmarks/studies/supergeo/held_out_parallelism.py read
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
RESULTS = HERE / "held_out_parallelism_results" / "held_out_parallelism.jsonl"
STORES = HERE.parents[2] / "basedata" / "walmart_weekly_sales.csv"
KINDS = {"simulated": 40, "noisier": 40, "stores": 8}


def _panel(kind, i):
    """The panel, its weeks before the design and those after it."""
    if kind != "stores":
        from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
        how = {} if kind == "simulated" else dict(factor="ar1", noise=0.2)
        d = make_seasonal_sales_panel(units_per_arm=48, arms=("A",), T=68, seed=i, **how)
        return d.assign(week=d["time"].rank(method="dense").astype(int)), 52, 16
    d = pd.read_csv(STORES).rename(columns={"store": "unit"}).assign(arm="A")
    d["week"] = d["week"] - 5 * i
    return d[d["week"].between(1, 104)], 80, 24


def one(job):
    kind, i = job
    warnings.simplefilter("ignore")
    from mlsynth import PANGEO
    from mlsynth.utils.pangeo_helpers.held_out_parallelism import held_out_parallelism, random_groups, sums
    d, before, after = _panel(kind, i)
    res = PANGEO(dict(df=d[d["week"] <= before], outcome="sales", arm="arm", unitid="unit", time="week",
                      max_supergeo_size=2, display_graphs=False, power_post_periods=[8])).fit()
    wide = d.pivot(index="unit", columns="week", values="sales")
    Y = wide.to_numpy()
    rows = lambda designs: [[wide.index.get_indexer(h) for h in (g.treatment, g.control)] for g in designs["A"].pairs]
    judged, returned = rows(res.held_out_designs), rows(res.arm_designs)
    told, later = res.held_out_parallelism["A"], held_out_parallelism(returned, Y, None, after)
    split = before - told.weeks

    def left(groups, starts):
        """The groups' gap variance over random groups', both summed over the windows that begin at ``starts``."""
        sizes = [tuple(len(h) for h in g) for g in groups]
        windows = [Y[:, s:s + told.weeks] for s in starts]
        return sum(sums(groups, w, None)[0] for w in windows) / sum(random_groups(sizes, w, None)[0] for w in windows)

    return dict(kind=kind, i=i, weeks=told.weeks, read=told.r2_read, held_out=told.r2_held_out, after=later.r2_held_out,
                random=told.r2_random, left_read=left(judged, range(split - told.weeks + 1)),
                left_held_out=left(judged, [split]), left_after=left(returned, [before]))


def run(workers):
    RESULTS.parent.mkdir(exist_ok=True)
    with Pool(workers) as pool:
        rows = pool.map(one, [(kind, i) for kind, n in KINDS.items() for i in range(n)], chunksize=1)
    RESULTS.write_text("".join(json.dumps(r) + "\n" for r in rows))


def read():
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines()]
    for kind in KINDS:
        r = [x for x in rows if x["kind"] == kind]
        span = lambda k: "{:.2f} ({:.2f} to {:.2f})".format(*(f([x[k] for x in r]) for f in (np.median, min, max)))
        print(f"\n{kind}: {len(r)} designs, windows of {r[0]['weeks']} weeks; median (smallest to largest)")
        for k in ("read", "held_out", "after"):
            print(f"  {k.replace('_', ' '):9s} R^2 {span(k):24s} gap left {span('left_' + k)}")
        print(f"  random    R^2 {span('random')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "read"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.workers) if a.what == "run" else read()
