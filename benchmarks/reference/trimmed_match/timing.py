"""google/trimmed_match's estimator timed on panels of 20, 87, 200 and 500 pairs, run in the reference environment by
run.sh: run.sh timing.py

Prints JSON: for each size, the per-pair differences (``y`` response, ``x`` spend) drawn here from a fixed seed, the
reference's estimate and trim rate on them, and the time of one ``TrimmedMatch(y, x, 0.25).Report(0.90, -1.0)``
call (the data-driven trim rate, at most 0.25) in milliseconds: the least over five rounds of the mean over a round
of calls, the first call untimed. The caller sets the thread counts (run.sh passes the environment through).

The panels: spend differences x = Gamma(2, 1) - 0.3, mostly positive with a few negative pairs, and responses
y = 2 x + t_3 noise, a heavy-tailed panel of the kind the trimming is for.
"""
import json
import sys
import time

import numpy as np
from trimmed_match import estimator

SIZES = (20, 87, 200, 500)
ROUNDS = 5


def panel(n):
    rng = np.random.default_rng(1000 + n)
    x = rng.gamma(2.0, 1.0, n) - 0.3
    y = 2.0 * x + rng.standard_t(3, n)
    return [float(v) for v in y], [float(v) for v in x]


out = []
for n in SIZES:
    y, x = panel(n)
    r = estimator.TrimmedMatch(y, x, 0.25).Report(0.90, -1.0)
    reps = max(3, 4000 // n)
    best = float("inf")
    for _ in range(ROUNDS):
        t = time.perf_counter()
        for _ in range(reps):
            estimator.TrimmedMatch(y, x, 0.25).Report(0.90, -1.0)
        best = min(best, (time.perf_counter() - t) / reps)
    out.append({"n": n, "y": y, "x": x, "estimate": r.estimate, "trim_rate": r.trim_rate, "ms": 1e3 * best})
json.dump(out, sys.stdout)
