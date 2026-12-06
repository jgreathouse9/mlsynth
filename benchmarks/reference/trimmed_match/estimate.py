"""google/trimmed_match's estimator on its own data, run in the reference environment by run.sh:
run.sh estimate.py

Prints JSON: for each case, the per-pair differences the estimator was given (``y`` response, ``x`` spend, in the
order the reference holds them), the arguments, and the reference's Report. The cases:

- ``readme``: the README's example, five pairs, confidence 0.80.
- ``post_test`` and ``post_cooldown``: ``example_data_for_post_analysis.csv`` through the post-analysis colab's own
  steps (``check_input_data``, the colab's period windows, ``prepare_data_for_post_analysis``,
  ``calculate_experiment_results`` at its defaults: confidence 0.80, max trim rate 0.25, the data-driven trim rate),
  on the test period alone and on the test and cooldown periods.
- ``post_test_trim10``: the test period at a fixed trim rate of 0.10 and confidence 0.90.
- ``post_test_max40``: the test period with the maximum trim rate at 0.40, past the C++ core's own cap of 0.30.
- ``sim_<seed>``: ``simulation_script.py`` at seeds 0 to 4 (100 geos, 2020-01-01 to 2020-06-30), its post-analysis
  dataset with the last 28 days as the test period, at the colab's defaults. The script injects no effect, so these
  are A/A tests whose spend differences are near zero.
"""
import importlib.util
import json
import platform
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
from trimmed_match import estimator
from trimmed_match.post_analysis import trimmed_match_post_analysis as pa

warnings.simplefilter("ignore")
clone = sys.argv[1]
data_dir = f"{clone}/trimmed_match/example_datasets"


def report(y, x, confidence=0.80, trim_rate=-1.0, max_trim_rate=0.25):
    r = estimator.TrimmedMatch(list(y), list(x), max_trim_rate).Report(confidence, trim_rate)
    return {
        "y": [float(v) for v in y], "x": [float(v) for v in x],
        "confidence": confidence, "trim_rate_arg": trim_rate, "max_trim_rate": max_trim_rate,
        "estimate": r.estimate, "std_error": r.std_error, "trim_rate": r.trim_rate,
        "ci_lower": r.conf_interval_low, "ci_upper": r.conf_interval_up,
        "trimmed_pairs": sorted(int(i) for i in r.trimmed_pairs_indices),
        "epsilons": [float(e) for e in r.epsilons],
        "candidates": [[c.trim_rate, c.iroas, c.std_error] for c in r.candidate_results],
    }


def contrasts(dt):
    """The per-pair differences calculate_experiment_results forms from prepare_data_for_post_analysis's output."""
    y = np.subtract(dt.treatment_response, dt.control_response)
    x = np.subtract(dt.treatment_cost, dt.control_cost)
    return y, x


def colab_periods(df):
    """The post-analysis colab's windows: design evaluation 2020-09-03 to 2020-10-01 (0), test 2020-11-04 to
    2020-12-01 (1), cooldown to 2020-12-16 (2), everything else -1."""
    d = df["date"]
    df["period"] = np.select(
        [d.between("2020-09-03", "2020-10-01"), d.between("2020-11-04", "2020-12-01"),
         (d > "2020-12-01") & (d <= "2020-12-16")], [0, 1, 2], default=-1)
    return df


cases = {"readme": report([1, 10, 3, 8, 5], [1, 5, 2, 5, 3], confidence=0.80)}

post = pd.read_csv(f"{data_dir}/example_data_for_post_analysis.csv", parse_dates=["date"])
post = colab_periods(pa.check_input_data(post.copy()))
for name, exclude, kw in [("post_test", True, {}), ("post_cooldown", False, {}),
                          ("post_test_trim10", True, {"confidence": 0.90, "trim_rate": 0.10}),
                          ("post_test_max40", True, {"max_trim_rate": 0.40})]:
    cases[name] = report(*contrasts(pa.prepare_data_for_post_analysis(post, exclude_cooldown=exclude)), **kw)

spec = importlib.util.spec_from_file_location("simulation_script", f"{data_dir}/simulation_script.py")
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
sim.FLAGS(["simulation_script", "--start_date=2020-01-01", "--end_date=2020-06-30", "--num_geos=100"])
for seed in range(5):
    with tempfile.TemporaryDirectory() as out:
        sim.FLAGS.random_seed, sim.FLAGS.output_dir = seed, out
        sim.main(["simulation_script"])
        df = pd.read_csv(f"{out}/simulated_postanalysis_dataset.csv", parse_dates=["date"])
    df = pa.check_input_data(df.drop(columns=["index"]))
    df["period"] = np.where(df["date"] > df["date"].max() - pd.Timedelta(days=28), 1, -1)
    cases[f"sim_{seed}"] = report(*contrasts(pa.prepare_data_for_post_analysis(df)))

commit = subprocess.run(["git", "-C", clone, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
json.dump({"cases": cases, "provenance": {
    "commit": commit, "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}},
    sys.stdout)
