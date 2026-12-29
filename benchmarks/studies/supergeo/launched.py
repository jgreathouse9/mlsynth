"""What weeks that arrive between the design and the launch do to an analysis that makes the design again.

48 markets of ``make_seasonal_sales_panel`` at its defaults, designed on 48 weeks with halves of at most two markets.
The experiment starts some weeks later, lasts 8 and moves every treated market by 10% of the average market's sales. It
is analysed twice: with the design made again from every week before the launch, and with the launched one read back
(``launched_design``). Per panel and number of weeks between:

  same       the launched groups that the design made again holds, of the 12 launched
  flipped    those among them whose other half counts as treated
  moved      the markets that changed sides, of 48, and how many of them are in the groups above
  cost       the launched groups' cost on all the weeks before the launch over the cheapest design's there, less 1
  again, launched   the estimate over the true effect, with the design made again and with the launched one

    python benchmarks/studies/supergeo/launched.py run --panels 24 --workers 4
    python benchmarks/studies/supergeo/launched.py read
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

RESULTS = Path(__file__).resolve().parent / "launched_results" / "launched.jsonl"
MARKETS, SIZE, DESIGNED, X, EFFECT = 48, 2, 48, 8, 0.10
BETWEEN = (0, 1, 2, 4)


def _groups(res):
    """Each group's two halves, and which was treated."""
    return {frozenset((frozenset(p.treatment), frozenset(p.control))): frozenset(p.treatment)
            for p in res.arm_designs["A"].pairs}


def _cost(groups, paths):
    """The objective: per group the squared gap of the halves' mean paths about its own mean, summed."""
    total = 0.0
    for a, b in map(tuple, groups):
        gap = paths[sorted(a)].mean(axis=1) - paths[sorted(b)].mean(axis=1)
        total += float(((gap - gap.mean()) ** 2).sum())
    return total


def one(job):
    seed, between = job
    warnings.simplefilter("ignore")
    from mlsynth import PANGEO
    from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
    launch = DESIGNED + between
    d = make_seasonal_sales_panel(units_per_arm=MARKETS, arms=("A",), T=DESIGNED + max(BETWEEN) + X, seed=seed)
    week = d["time"].rank(method="dense").astype(int)      # one panel a seed, cut where its experiment ends
    d, week = d[week <= launch + X].copy(), week[week <= launch + X]
    d["post"] = (week > launch).astype(int)
    fit = dict(outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=SIZE, display_graphs=False,
               compute_power=False)
    design = PANGEO({"df": d[week <= DESIGNED], **fit}).fit()
    effect = EFFECT * d["sales"].mean()
    d.loc[(week > launch) & d["unit"].isin(design.selected_units), "sales"] += effect
    again = PANGEO({"df": d, "post_col": "post", **fit}).fit()
    launched = PANGEO({"df": d, "post_col": "post", "launched_design": design, **fit}).fit()
    was, now = _groups(design), _groups(again)
    same = [g for g in was if g in now]
    moved = set(design.selected_units) ^ set(again.selected_units)
    paths = d[week <= launch].pivot(index="time", columns="unit", values="sales")
    return dict(seed=seed, between=between, groups=len(was), same=len(same),
                flipped=sum(was[g] != now[g] for g in same), moved=len(moved),
                moved_same=len(moved & {u for g in same for h in g for u in h}),
                cost=_cost(was, paths) / _cost(now, paths) - 1.0,
                again=again.effects.program.att / effect, launched=launched.effects.program.att / effect)


def run(panels, workers):
    RESULTS.parent.mkdir(exist_ok=True)
    with Pool(workers) as pool:
        rows = pool.map(one, list(itertools.product(range(panels), BETWEEN)), chunksize=1)
    RESULTS.write_text("".join(json.dumps(r) + "\n" for r in rows))


def read():
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines()]
    span = lambda v, f: f"{f(np.median(v))} ({f(min(v))} to {f(max(v))})"
    pct, two, whole = (lambda x: f"{round(100 * x, 1) + 0.0:.1f}%"), (lambda x: f"{x:.2f}"), (lambda x: f"{x:.0f}")
    print(f"{len({r['seed'] for r in rows})} panels; median (smallest to largest) unless a sum over the panels")
    for b in BETWEEN:
        r = [x for x in rows if x["between"] == b]
        col = lambda k: [x[k] for x in r]
        print(f"\n{b} weeks between the design and the launch")
        print(f"  groups found again          {sum(col('same'))} of {sum(col('groups'))}, "
              f"{sum(col('flipped'))} with the other half treated")
        print(f"  markets that changed sides  {span(col('moved'), whole)} of {MARKETS}; "
              f"{sum(col('moved_same'))} of {sum(col('moved'))} in groups found again")
        print(f"  launched groups' extra cost {span(col('cost'), pct)}")
        print(f"  estimate over the effect, design made again  {span(col('again'), two)}")
        print(f"  estimate over the effect, launched design    {span(col('launched'), two)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "read"))
    ap.add_argument("--panels", type=int, default=24)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.panels, a.workers) if a.what == "run" else read()
