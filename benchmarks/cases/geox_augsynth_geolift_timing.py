"""GEOX's augsynth engine against GeoLift's market selection, in wall time.

Invariant 11 in ``CLAUDE.md``: where a reference implementation exists, ours
runs at least as fast on the same inputs, timed single-threaded. The reference
here is ``GeoLiftMarketSelection`` (GeoLift-Legacy 2.7.5, augsynth 0.2.0) on the
walkthrough configuration that ``geox_augsynth_geolift`` cross-validates, and
the inputs are that case's: 40 markets over 90 days, chicago forced in,
honolulu out, durations 10 and 15, treatment sizes 2 to 5, effects 0 to 0.2,
plain SCM (``model = "none"``), 1,000 conformal draws. Four arms: block and iid
conformal inference, each at ``dtw = 0`` and ``dtw = 1``.

Both sides are timed in the same job, on one thread. R runs
``benchmarks/reference/geox_geolift/timing.sh``, which sources the pinned
GeoLift-Legacy and MarketMatching checkouts as ``reference.R`` does and reports
each arm's fastest of three runs in one R session. GEOX runs each arm three
times in this process after one warm-up fit, which compiles the numba kernels.
Two ratios are pinned, each at most 1: the slowest arm's, GEOX's fastest run
over GeoLift's, and the first fit's, compilation included, over GeoLift's
fastest run of the same arm, since a user's first call pays the compilation.

A fast run counts only if it computes the same thing. Block conformal
inference carries no randomness, so on the two block arms GEOX's ranked
shortlist must equal R's live ``BestMarkets`` row for row (location, duration,
rank, MDE, investment), and R's live table must equal the committed gold from
``reference.R``, which also catches a timing call that drifted from the
reference call. The iid arms are timed but not compared: their shortlists
differ by Monte Carlo below the top nine (``geox_augsynth_geolift``).

Measured on the branch that added this case (4 CPUs, R 4.3.3 with reference
BLAS, fastest of three, block then iid at dtw 0 and 1): GeoLift 15.44 s,
11.99 s, 19.21 s and 13.42 s; GEOX 0.63 s, 0.21 s, 0.58 s and 0.26 s, a slowest
ratio of 0.041; GEOX's first fit 3.17 s with compilation, against GeoLift's
15.44 s. The case skips when R, the packages or the checkouts are
missing; ``benchmarks/R/install_geolift_ref.sh`` provisions them, and the daily
benchmark job runs it.
"""
from __future__ import annotations

import os
import subprocess
import time
import warnings
from pathlib import Path

import pandas as pd

from benchmarks.compare import BenchmarkSkipped

_ROOT = Path(__file__).resolve().parents[2]
_REF = _ROOT / "benchmarks" / "reference" / "geox_geolift"
_ARMS = ("block_0", "block_1", "iid_0", "iid_1")
_THREADS = {v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                             "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                             "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")}
_ROUNDS = 3
_COLUMNS = ["location", "duration", "rank", "mde", "investment"]

_cache: dict = {}


def parse_timing(text: str) -> dict:
    """timing.R's output: each arm's fastest time, every run, its BestMarkets."""
    times, runs, rows, session = {}, {}, {a: [] for a in _ARMS}, {}
    for line in text.splitlines():
        if not line.strip():
            continue
        f = line.split("\t")
        if f[0] == "time" and len(f) == 4:
            times[f[1]] = float(f[2])
            runs[f[1]] = [float(x) for x in f[3].split(",")]
        elif f[0] == "best" and len(f) == 7:
            rows.setdefault(f[1], []).append(
                (f[2], int(f[3]), int(f[4]), float(f[5]), float(f[6])))
        elif f[0] == "session" and len(f) == 3:
            session[f[1]] = f[2]
        else:
            raise RuntimeError(f"timing.R: unrecognised line {line!r}")
    absent = [a for a in _ARMS if a not in times]
    if absent:
        raise RuntimeError(f"timing.R reported no time for {', '.join(absent)}")
    best = {a: pd.DataFrame(r, columns=_COLUMNS) for a, r in rows.items()}
    return {"time": times, "runs": runs, "best": best, "session": session}


def time_ratios(ours: dict, ref: dict) -> dict:
    """GEOX's time over GeoLift's, per arm."""
    absent = [a for a in _ARMS if a not in ours or a not in ref]
    if absent:
        raise RuntimeError(f"no time on both sides for {', '.join(absent)}")
    return {a: ours[a] / ref[a] for a in _ARMS}


def _keyed(table: pd.DataFrame) -> pd.DataFrame:
    return table[_COLUMNS].assign(
        duration=table["duration"].astype(int), rank=table["rank"].astype(int),
        mde=table["mde"].astype(float).round(9),
        investment=table["investment"].astype(float).round(2))


def rows_equal(ref: pd.DataFrame, other: pd.DataFrame) -> int:
    """How many of the reference's rows ``other`` reproduces, field for field,
    less one for each row ``other`` has that the reference does not. A row that
    differs in one field counts twice: once as a reference row not reproduced,
    once as a row the reference does not have. The count equals the reference's
    length only when the two tables hold the same rows."""
    a, b = _keyed(ref), _keyed(other)
    matched = len(a.merge(b.drop_duplicates(), on=_COLUMNS, how="inner"))
    extra = len(b) - len(b.merge(a.drop_duplicates(), on=_COLUMNS, how="inner"))
    return matched - extra


def gold_best(dtw: int) -> pd.DataFrame:
    """reference.R's committed BestMarkets for the block arm at ``dtw``."""
    g = pd.read_csv(_REF / f"best_block_{dtw}.csv")
    return pd.DataFrame({"location": g["location"], "duration": g["duration"],
                         "rank": g["rank"], "mde": g["EffectSize"],
                         "investment": g["Investment"]})


def _reference() -> dict:
    if "ref" not in _cache:
        out = subprocess.run(["bash", str(_REF / "timing.sh"), str(_ROUNDS)],
                             capture_output=True, text=True,
                             env={**os.environ, **_THREADS})
        if out.returncode == 3:
            raise BenchmarkSkipped(out.stderr.strip())
        if out.returncode != 0:
            raise RuntimeError(
                f"GeoLift timing failed: {out.stderr.strip()[-500:]}")
        _cache["ref"] = parse_timing(out.stdout)
    return _cache["ref"]


def _fit(df: pd.DataFrame, arm: str) -> pd.DataFrame:
    from benchmarks.cases.geox_augsynth_geolift import walkthrough_config
    from mlsynth import GEOX

    ctype, dtw = arm.split("_")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = GEOX(walkthrough_config(df, conformal_type=ctype,
                                      dtw=float(dtw))).fit()
    p = res.power
    return pd.DataFrame({"location": p["candidate"].map(lambda c: ", ".join(sorted(c))),
                         "duration": p["duration"], "rank": p["rank"],
                         "mde": p["mde"], "investment": p["investment"]})


def _ours() -> dict:
    if "ours" not in _cache:
        from threadpoolctl import threadpool_limits
        try:
            import numba
            numba.set_num_threads(1)
        except ImportError:
            pass
        df = pd.read_csv(_ROOT / "basedata" / "geolift_market_data.csv")
        times, best = {}, {}
        with threadpool_limits(limits=1):
            t = time.perf_counter()
            _fit(df, _ARMS[0])
            cold = time.perf_counter() - t
            for arm in _ARMS:
                fastest = float("inf")
                for _ in range(_ROUNDS):
                    t = time.perf_counter()
                    best[arm] = _fit(df, arm)
                    fastest = min(fastest, time.perf_counter() - t)
                times[arm] = fastest
        _cache["ours"] = {"time": times, "cold": cold, "best": best}
    return _cache["ours"]


def run() -> dict:
    ref = _reference()                 # skips without R or the checkouts
    ours = _ours()
    ratios = time_ratios(ours["time"], ref["time"])
    ref_gold = ours_ref = 0
    for w in (0, 1):
        arm = f"block_{w}"
        ref_gold += rows_equal(gold_best(w), ref["best"][arm])
        ours_ref += rows_equal(ref["best"][arm], ours["best"][arm])
    return {
        # invariant 11: GEOX at least as fast as GeoLift on every arm
        "max_time_ratio": max(ratios.values()),
        # and on a user's first call, numba compilation included
        "cold_time_ratio": ours["cold"] / ref["time"][_ARMS[0]],
        # the timed runs are the reference's computation
        "block_rows_reference_equal_gold": float(ref_gold),
        "block_rows_ours_equal_reference": float(ours_ref),
    }


def comparison() -> dict:
    """Wall time per arm, GEOX against GeoLiftMarketSelection."""
    ref, ours = _reference(), _ours()
    rows = [{"quantity": f"{a}: seconds, fastest of {_ROUNDS}",
             "mlsynth": round(ours["time"][a], 3), "reference": round(ref["time"][a], 3)}
            for a in _ARMS]
    rows.append({"quantity": "block_0: first fit, numba compilation included (s)",
                 "mlsynth": round(ours["cold"], 3), "reference": round(ref["time"]["block_0"], 3)})
    s = ref["session"]
    return {
        "rows": rows,
        "mlsynth_call": {"function": "mlsynth.GEOX",
                         "config": {"engine": "augsynth", "augment": None,
                                    "conformal_type": "block | iid", "dtw": "0 | 1"}},
        "reference": {"impl": "GeoLift-Legacy GeoLiftMarketSelection (sourced, model = 'none')",
                      "version": f"{s.get('R', '?')}, augsynth {s.get('augsynth', '?')}, "
                                 f"dtw {s.get('dtw', '?')}, BLAS {s.get('BLAS', '?')}"},
    }


# Cross-validation in wall time (invariant 11), on one machine and one thread.
# Both ratios are pinned to [0, 1]; the block shortlists are pinned exactly, 24
# designs at dtw = 0 and 14 at dtw = 1. Skips without the R reference.
EXPECTED = {
    "max_time_ratio": (0.5, 0.5),
    "cold_time_ratio": (0.5, 0.5),
    "block_rows_reference_equal_gold": (38.0, 0.0),
    "block_rows_ours_equal_reference": (38.0, 0.0),
}
