"""Driver: the numpy port against the R gold, seam by seam.

    python benchmarks/studies/geolift_dtw/run.py

Needs nothing beyond this repository: the R output is frozen under ``gold/``
(``reference.R`` regenerates it from checkouts of GeoLift-Legacy,
MarketMatching and dtw). Four sections:

1. The pair quantities at ``dtw = 1``: raw distance, relative distance and
   correlation for all 1,560 ordered pairs.
2. The ranked neighbour table, cell by cell, at four weights with and without
   an excluded market.
3. ``dtw = 0``: GEOX's existing correlation ranking against the R.
4. What the weight changes downstream: the candidate test regions GEOX would
   nominate for the walkthrough's configuration, by weight.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from benchmarks.studies.geolift_dtw import port                      # noqa: E402
from mlsynth.utils.geox_helpers.candidates import (                  # noqa: E402
    generate_candidate_markets)
from mlsynth.utils.geox_helpers.similarity import (                  # noqa: E402
    rank_markets_by_correlation)

GOLD = Path(__file__).resolve().parent / "gold"
PANEL = ROOT / "basedata" / "geolift_market_data.csv"
WEIGHTS = (0.25, 0.5, 0.75, 1)
SETS = (("all", ()), ("excl", ("honolulu",)))


def wide(drop=()) -> pd.DataFrame:
    panel = pd.read_csv(PANEL)
    out = panel.pivot(index="date", columns="location", values="Y").sort_index()
    return out[[c for c in sorted(out.columns) if c not in drop]]


def as_table(ranked: pd.DataFrame) -> np.ndarray:
    return np.column_stack([ranked.index.to_numpy(), ranked.to_numpy()])


def section_pairs() -> None:
    gold = pd.read_csv(GOLD / "best_matches_dtw1.csv", skipinitialspace=True)
    gold["BestControl"] = gold["BestControl"].str.strip()
    panel = wide()
    pairs = port.pair_table(panel)
    where = {unit: k for k, unit in enumerate(panel.columns)}
    a = gold["location"].map(where).to_numpy()
    b = gold["BestControl"].map(where).to_numpy()
    print(f"1. pair quantities, {len(gold)} ordered pairs, largest absolute difference")
    for name, ours, theirs in (
            ("raw distance", pairs.raw_distance, gold["RAWDIST"]),
            ("relative distance", pairs.relative_distance, gold["RelativeDistance"]),
            ("correlation", pairs.correlation, gold["Correlation"])):
        print(f"   {name:<18} {np.abs(ours[a, b] - theirs.to_numpy()).max():.3g}")


def section_tables() -> None:
    print("2. ranked neighbour table, cells equal to the R")
    same = total = 0
    for tag, drop in SETS:
        for weight in WEIGHTS:
            gold = pd.read_csv(GOLD / f"best_controls_{tag}_{weight}.csv",
                               header=None).to_numpy()
            equal = gold == as_table(port.rank_markets_by_dtw(wide(drop), float(weight)))
            same, total = same + int(equal.sum()), total + equal.size
            print(f"   dtw={weight:<4} {tag:<4} {int(equal.sum())}/{equal.size}")
    print(f"   total {same}/{total}")


def section_zero() -> None:
    print("3. dtw = 0, GEOX's correlation ranking equal to the R")
    for tag, drop in SETS:
        gold = pd.read_csv(GOLD / f"best_controls_{tag}_0.csv", header=None).to_numpy()
        equal = gold == as_table(rank_markets_by_correlation(wide(drop)))
        print(f"   {tag:<4} {int(equal.sum())}/{equal.size}")


def section_candidates() -> None:
    print("4. candidate regions, chicago forced in and honolulu out, by weight")
    panel = wide()
    tables = {0: rank_markets_by_correlation(panel)}
    tables.update({w: port.rank_markets_by_dtw(panel, float(w)) for w in (0.5, 1)})
    for size in (2, 3, 4, 5):
        sets = {w: set(generate_candidate_markets(
            t, size, to_be_treated=["chicago"], not_to_be_treated=["honolulu"]))
            for w, t in tables.items()}
        counts = ", ".join(f"dtw={w}: {len(s)}" for w, s in sets.items())
        print(f"   N={size}  {counts}  shared by dtw=0 and dtw=1: {len(sets[0] & sets[1])}")


def section_timing() -> None:
    panel = wide()
    reps = 50
    start = time.perf_counter()
    for _ in range(reps):
        port.rank_markets_by_dtw(panel, 0.5)
    print(f"5. one ranking of {panel.shape[1]} markets over {panel.shape[0]} periods: "
          f"{(time.perf_counter() - start) / reps * 1e3:.2f} ms")


if __name__ == "__main__":
    for section in (section_pairs, section_tables, section_zero,
                    section_candidates, section_timing):
        section()
