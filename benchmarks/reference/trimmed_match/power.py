"""google/trimmed_match's power analysis on its example design data, run in the reference environment by run.sh:
  run.sh power.py <pairings.json>

The design colab's path: TrimmedMatchGeoXDesign with the colab's windows (design 2020-01-01 to 2020-12-29,
evaluation 2020-12-02 to 2020-12-29) and a given pairing, then report_candidate_designs, which runs
MatchedPairsRMSE: per simulation a fair coin per pair, the treated geos' spend changed in proportion to their
evaluation-window spend so that the expected total change is the budget, the response moved by the hypothesized
iROAS times that change, and the geo-level Trimmed Match estimate on the evaluation window. The RMSE is over the
simulations; the colab's minimum detectable iROAS is the RMSE times CalculateMinDetectableIroas's multiplier.

The pairings are the package's own example pairs (example_geo_pairs.csv, the pairs not marked Filtered) and every
pairing in <pairings.json>, a JSON object mapping a name to a list of [geo1, geo2]. Each is evaluated go-dark and
heavy-up at the colab's two budgets (300000 and 125000), the colab's hypothesized iROAS of 0 and 200 simulations,
at the colab's maximum trim rate of 0.10 and with no trimming (0.0). Printed as JSON."""
import json
import platform
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
from trimmed_match.design import trimmed_match_design as tmd
from trimmed_match.design.common_classes import GeoXType, TimeWindow
from trimmed_match.design.util import CalculateMinDetectableIroas

warnings.filterwarnings("ignore")
clone, path = sys.argv[1], sys.argv[2]
data = f"{clone}/trimmed_match/example_datasets"
df = pd.read_csv(f"{data}/example_data_for_design.csv", parse_dates=["date"])
example = pd.read_csv(f"{data}/example_geo_pairs.csv")
example = example[example.assignment != "Filtered"].sort_values(["pair", "geo"])
pairings = {"example": [[int(g.iloc[0]), int(g.iloc[1])] for _, g in example.groupby("pair").geo]}
with open(path) as f:
    pairings.update(json.load(f))

BUDGETS = [300000.0, 125000.0]
MULTIPLIER = CalculateMinDetectableIroas(0.10, 0.80).rmse_multiplier
rows = []
for name, pairs in pairings.items():
    table = pd.DataFrame({"geo1": [a for a, _ in pairs], "geo2": [b for _, b in pairs],
                          "pair": range(1, len(pairs) + 1)})
    for geox in ("GO_DARK", "HEAVY_UP"):
        for max_trim_rate in (0.10, 0.0):
            design = tmd.TrimmedMatchGeoXDesign(
                GeoXType[geox], pretest_data=df,
                time_window_for_design=TimeWindow(pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-29")),
                time_window_for_eval=TimeWindow(pd.Timestamp("2020-12-02"), pd.Timestamp("2020-12-29")),
                response="response", spend_proxy="cost", pairs=[table.copy()])
            res, _ = design.report_candidate_designs(budget_list=BUDGETS, iroas_list=[0.0],
                                                     num_simulations=200, max_trim_rate=max_trim_rate)
            for _, r in res.iterrows():
                rows.append({"pairing": name, "geox_type": geox, "max_trim_rate": max_trim_rate,
                             "budget": float(r.budget), "num_pairs": int(r.num_pairs), "rmse": float(r.rmse),
                             "std": float(r["std"]), "bias": float(r.bias), "trim_rate": float(r.trim_rate),
                             "experiment_spend": float(r.experiment_spend),
                             "min_detectable_iroas": float(r.rmse * MULTIPLIER)})

commit = subprocess.run(["git", "-C", clone, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
json.dump({"rows": rows, "multiplier": float(MULTIPLIER), "pairings": pairings, "provenance": {
    "commit": commit, "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}},
    sys.stdout)
