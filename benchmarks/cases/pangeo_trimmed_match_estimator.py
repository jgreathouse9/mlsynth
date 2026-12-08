"""Cross-validation: PANGEO's Trimmed Match estimator against google/trimmed_match's, run live on its own data.

Trimmed Match (Chen and Au, "Robust causal inference for incremental return on ad spend with randomized paired geo
experiments", Ann. Appl. Stat. 16(1) (2022) 1-20) estimates the incremental return on ad spend from the per-pair
treatment-minus-control differences in response and spend, trimming the pairs whose residuals are most extreme.
PANGEO reports it with ``trimmed_match=True`` (``results.effects.trimmed``); the estimator itself is
:func:`mlsynth.utils.pangeo_helpers.trimmed_match.fit_trimmed_match`, which takes the per-pair differences alone.
Under ``rule="reference"`` it applies the package's trim-rate grid, its standard-error rule for choosing the rate
and its normal-quantile interval, so the two must agree.

The reference runs live and unmodified: ``benchmarks/reference/trimmed_match/install.sh`` clones the package at a
pinned commit, builds its own virtual environment, compiles its C++ core with the system compiler and runs the
package's own tests there; ``run.sh estimate.py`` then runs ``TrimmedMatch(...).Report(...)`` in that environment
and prints, for each case, the per-pair differences it was given and its report. mlsynth fits the same differences.
The case skips when the reference environment has not been built.

The cases (``estimate.py`` holds their construction):

- the README's example, five pairs at confidence 0.80;
- ``example_data_for_post_analysis.csv`` (57 pairs) through the post-analysis colab's own steps and windows, on the
  test period and on the test and cooldown periods, at the colab's defaults (confidence 0.80, maximum trim rate
  0.25, the data-driven trim rate), on the test period at a fixed trim rate of 0.10 and confidence 0.90, and on the
  test period with the maximum trim rate at 0.40, past the C++ core's own cap of 0.30 (the reference chooses 17/57,
  the cap's edge);
- ``simulation_script.py`` at seeds 0 to 4 (50 pairs each), its post-analysis dataset with the last 28 days as the
  test period, at the colab's defaults. The script injects no effect, so these are A/A tests whose spend differences
  are near zero and whose estimates range from -242 to 162: inputs on which the trim-rate rule and the interval are
  least stable.

Measured: on all ten cases the trim rate, the trimmed pairs and every candidate on the trim-rate grid are the
same. Estimates, interval ends and standard errors agree to 4e-11 relative on the README example and to 1e-15
elsewhere. The README example's differences have tied spends, which the reference breaks by perturbing the data by
2^-40 times a fixed pattern; mlsynth resolves ties exactly, so the two differ by the perturbation's effect.

Timing (invariant 11, at least as fast as the reference): ``run.sh timing.py`` times the reference's
``TrimmedMatch(y, x, 0.25).Report(0.90, -1.0)`` on seeded heavy-tailed panels of 20, 87, 200 and 500 pairs, and
mlsynth's ``fit_trimmed_match`` is timed on the same panels the same way: the least over five rounds of the mean
over a round of calls, after one untimed call, with one thread for OpenMP, OpenBLAS and MKL in both processes.
The check is the largest ratio of mlsynth's time to the reference's over the four sizes, which must not exceed
1. Measured over five runs: 0.15 to 0.21 against 0.19 to 0.22 ms at 20 pairs, 0.78 to 0.93 against 0.98 to
1.08 ms at 87, 4.1 to 4.5 against 6.6 to 7.3 ms at 200 and 28 to 30 against 72 to 80 ms at 500 (ratios 0.76 to
0.95, 0.80 to 0.88, 0.58 to 0.64 and 0.37 to 0.40; the reference's own times vary by about 15% between runs). On
these panels the two choose the same trim rate and estimates agree to 1e-9.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from benchmarks.compare import BenchmarkSkipped

_ROOT = Path(__file__).resolve().parents[2]
_REF = _ROOT / "benchmarks" / "reference" / "trimmed_match"
_cache: dict = {}


def _reference() -> dict:
    """The reference's cases from run.sh in its environment; skips when that environment is not built."""
    if "ref" not in _cache:
        out = subprocess.run(["bash", str(_REF / "run.sh"), "estimate.py"], capture_output=True, text=True)
        if out.returncode == 3:
            raise BenchmarkSkipped(out.stderr.strip())
        if out.returncode != 0:
            raise RuntimeError(f"trimmed_match reference failed: {out.stderr.strip()[-500:]}")
        _cache["ref"] = json.loads(out.stdout)
    return _cache["ref"]


_THREADS = {v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}
_ROUNDS = 5


def _timing() -> list:
    """The reference's timing panels and times (run.sh timing.py, one thread), with mlsynth's fit and time on each.

    mlsynth is timed in this process: its fit runs one compiled kernel and no BLAS call, so it uses one thread
    whatever the counts; the counts are set for the reference's process, whose numpy could otherwise thread."""
    if "timing" not in _cache:
        from mlsynth.utils.pangeo_helpers.trimmed_match import fit_trimmed_match
        out = subprocess.run(["bash", str(_REF / "run.sh"), "timing.py"], capture_output=True, text=True,
                             env={**os.environ, **_THREADS})
        if out.returncode == 3:
            raise BenchmarkSkipped(out.stderr.strip())
        if out.returncode != 0:
            raise RuntimeError(f"trimmed_match timing failed: {out.stderr.strip()[-500:]}")
        rows = json.loads(out.stdout)
        for r in rows:
            fit = lambda: fit_trimmed_match(r["y"], r["x"], level=0.90, max_trim_rate=0.25, rule="reference")
            r["fit"] = fit()
            reps = max(3, 4000 // r["n"])
            best = float("inf")
            for _ in range(_ROUNDS):
                t = time.perf_counter()
                for _ in range(reps):
                    fit()
                best = min(best, (time.perf_counter() - t) / reps)
            r["ours_ms"] = 1e3 * best
        _cache["timing"] = rows
    return _cache["timing"]


def _fits() -> dict:
    """mlsynth's fit on each case's differences, under the reference's rules."""
    if "fits" not in _cache:
        from mlsynth.utils.pangeo_helpers.trimmed_match import fit_trimmed_match
        _cache["fits"] = {
            name: fit_trimmed_match(c["y"], c["x"], level=c["confidence"],
                                    trim_rate=None if c["trim_rate_arg"] < 0 else c["trim_rate_arg"],
                                    max_trim_rate=c["max_trim_rate"], rule="reference")
            for name, c in _reference()["cases"].items()}
    return _cache["fits"]


def _scale(c) -> float:
    """The size an estimate's error is measured against: the estimate, or its standard error when that is larger."""
    return max(abs(c["estimate"]), c["std_error"])


def run() -> dict:
    cases = _reference()["cases"]                   # skips without the clone or environment
    fits = _fits()
    est, ci, se, cand = [], [], [], []
    same_rate = same_pairs = same_grid = 0
    for name, c in cases.items():
        f = fits[name]
        width = c["ci_upper"] - c["ci_lower"]
        est.append(abs(f.estimate - c["estimate"]) / _scale(c))
        ci += [abs(f.ci_lower - c["ci_lower"]) / width, abs(f.ci_upper - c["ci_upper"]) / width]
        se.append(abs(f.std_error - c["std_error"]) / c["std_error"])
        same_rate += f.trim_rate == c["trim_rate"]
        same_pairs += sorted(f.trimmed_pairs) == c["trimmed_pairs"]
        same_grid += [k.trim_rate for k in f.candidates] == [r for r, _, _ in c["candidates"]]
        for k, (_, iroas, s) in zip(f.candidates, c["candidates"]):
            cand += [abs(k.estimate - iroas) / max(abs(iroas), s), abs(k.std_error - s) / s]
    readme = fits["readme"]
    timing = _timing()
    agree = sum(r["fit"].trim_rate == r["trim_rate"]
                and abs(r["fit"].estimate - r["estimate"]) <= 1e-9 * max(1.0, abs(r["estimate"])) for r in timing)
    return {
        "n_cases": float(len(cases)),
        "trim_rate_equal": float(same_rate),
        "trimmed_pairs_equal": float(same_pairs),
        "candidate_grid_equal": float(same_grid),
        "max_estimate_rel_err": float(max(est)),
        "max_ci_rel_err": float(max(ci)),
        "max_std_error_rel_err": float(max(se)),
        "max_candidate_rel_err": float(max(cand)),
        # the README prints its example at two decimals: iroas=1.60, ci=(1.52, 1.66)
        "readme_estimate": readme.estimate,
        "readme_ci_lower": readme.ci_lower,
        "readme_ci_upper": readme.ci_upper,
        # descriptors of the colab's analysis of its example data
        "post_test_estimate": fits["post_test"].estimate,
        "post_test_trimmed_per_side": float(fits["post_test"].trimmed_per_side),
        # invariant 11: the timing panels agree, and mlsynth is at least as fast at every size
        "timing_panels_agree": float(agree),
        "max_time_ratio": max(r["ours_ms"] / r["ms"] for r in timing),
    }


def comparison() -> dict:
    """mlsynth's Trimmed Match against google/trimmed_match's, case by case."""
    cases = _reference()["cases"]
    fits = _fits()
    rows = []
    for name, c in cases.items():
        f = fits[name]
        rows += [
            {"quantity": f"{name}: estimate", "mlsynth": round(f.estimate, 9), "reference": round(c["estimate"], 9)},
            {"quantity": f"{name}: ci_lower", "mlsynth": round(f.ci_lower, 9), "reference": round(c["ci_lower"], 9)},
            {"quantity": f"{name}: ci_upper", "mlsynth": round(f.ci_upper, 9), "reference": round(c["ci_upper"], 9)},
            {"quantity": f"{name}: trim rate", "mlsynth": round(f.trim_rate, 9), "reference": round(c["trim_rate"], 9)},
            {"quantity": f"{name}: trimmed pairs", "mlsynth": len(f.trimmed_pairs),
             "reference": len(c["trimmed_pairs"])},
        ]
    for r in _timing():
        rows.append({"quantity": f"time per fit, {r['n']} pairs (ms)", "mlsynth": round(r["ours_ms"], 3),
                     "reference": round(r["ms"], 3)})
    prov = _reference()["provenance"]
    return {
        "rows": rows,
        "mlsynth_call": {"function": "mlsynth.utils.pangeo_helpers.trimmed_match.fit_trimmed_match",
                         "config": {"rule": "reference"}},
        "reference": {"impl": "google/trimmed_match TrimmedMatch(...).Report(...) "
                              "(live, own environment, C++ core compiled without Bazel)",
                      "version": f"commit {prov['commit']}, Python {prov['python']}, numpy {prov['numpy']}, "
                                 f"pandas {prov['pandas']}"},
    }


# Cross-validation (scenario: full repo, live Python reference). Exact agreement on the discrete choices (trim
# rate, trimmed pairs, grid); the continuous quantities to 1e-9 relative, which holds the README example's
# tie-breaking perturbation (4e-11) with room. Skips without the reference.
EXPECTED = {
    "n_cases": (10.0, 0.0),
    "trim_rate_equal": (10.0, 0.0),
    "trimmed_pairs_equal": (10.0, 0.0),
    "candidate_grid_equal": (10.0, 0.0),
    "max_estimate_rel_err": (0.0, 1e-9),
    "max_ci_rel_err": (0.0, 1e-9),
    "max_std_error_rel_err": (0.0, 1e-9),
    "max_candidate_rel_err": (0.0, 1e-9),
    "readme_estimate": (1.60, 5e-3),
    "readme_ci_lower": (1.52, 5e-3),
    "readme_ci_upper": (1.66, 5e-3),
    "post_test_estimate": (0.180412, 1e-6),
    "post_test_trimmed_per_side": (12.0, 0.0),
    "timing_panels_agree": (4.0, 0.0),
    # at most 1: mlsynth's time over the reference's, the largest over the four sizes
    "max_time_ratio": (0.5, 0.5),
}
