"""Prop 99 through the front door: ``python -m benchmarks.studies.qp_front_door.run``."""
from __future__ import annotations

import csv
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.studies.qp_front_door.front_door import TRAJECTORY, solve
from mlsynth.utils.solvers import fastqp
from mlsynth.utils.solvers.active_set import solve_simplex_qp

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "results"


def prop99():
    """Cigarette sales 1970-1988: 38 donor states, California, donor names."""
    d = pd.read_csv(ROOT / "basedata" / "smoking_data.csv")
    pre = d.pivot(index="year", columns="state", values="cigsale").loc[:1988]
    donors = pre.drop(columns="California")
    return donors.to_numpy(), pre["California"].to_numpy(), list(donors.columns)


def _median_ms(fn, reps=300):
    fn()                                          # the first call compiles
    t = []
    for _ in range(reps):
        a = time.perf_counter()
        fn()
        t.append(time.perf_counter() - a)
    return 1e3 * statistics.median(t)


def main():  # pragma: no cover - a script
    B, A, names = prop99()
    OUT.mkdir(exist_ok=True)
    for method in TRAJECTORY:
        solve(B, A, method=method, max_iter=2, trajectory=True)      # compile, untimed
        s = solve(B, A, method=method, names=names, trajectory=True)
        print(s.summary(names), "\n")
        with open(OUT / f"prop99_{method}.csv", "w", newline="") as fh:
            out = csv.DictWriter(fh, TRAJECTORY[method])
            out.writeheader()
            out.writerows(s.work.trajectory)
        (OUT / f"prop99_{method}.txt").write_text(s.summary(names) + "\n")
    s = solve(B, A)
    near = np.argsort(np.where(s.result.weights > 0, np.inf, s.result.prices))[:5]
    print("cheapest states left out:",
          ", ".join(f"{names[j]} {s.result.prices[j]:.2f}" for j in near))
    w0 = solve_simplex_qp(B, A)
    print("largest weight difference from the library's solver:",
          f"{np.abs(w0 - s.result.weights).max():.1e}")
    # fastqp takes contiguous arrays; pandas hands over strided ones
    C, a = np.ascontiguousarray(B), np.ascontiguousarray(A)
    print(f"library, Python {_median_ms(lambda: solve_simplex_qp(B, A)):.2f} ms, "
          f"library, compiled {_median_ms(lambda: fastqp.solve(C, a)):.2f} ms, "
          f"front door {_median_ms(lambda: solve(B, A)):.2f} ms, with trajectory "
          f"{_median_ms(lambda: solve(B, A, trajectory=True)):.2f} ms")
    parts = [solve(B, A).work for _ in range(300)]
    print(f"front door: solving {1e3 * statistics.median(p.solve_seconds for p in parts):.2f} ms, "
          f"record {1e3 * statistics.median(p.record_seconds for p in parts):.2f} ms")


if __name__ == "__main__":  # pragma: no cover
    main()
