"""google/trimmed_match's cross-validated design and the held-out RMSE of designs, on its example design data,
run in the reference environment by run.sh:  run.sh holdout.py <spec.json>

<spec.json> is {"windows": ["2020-12-02", ...], "budget": 300000.0, "designs": {"2020-12-02": {"<name>":
[[[geo, ...], [geo, ...]], ...]}}}: test windows by first day, the budget, and for each window any designs to
score beside the package's own, each a list of pairs of units, a unit a list of geos. For each window start s,
with W the 28 days from s:

1. The package's design from the days before s, as the design colab runs it with cross validation:
   TrimmedMatchGeoXDesign(HOLD_BACK) with the design window from the first day to the day before s and the
   evaluation window the 28 days before s, the package's default matching metrics (response, and spend with
   weight 0.01); create_geo_pairs pairs the geos on the days before that evaluation window, and
   report_candidate_designs scores every candidate (the full pairing, then the pairing less its 1, 2, ... pairs
   farthest apart) on the evaluation window at the budget, a hypothesized iROAS of 0 and 200 simulations. The
   colab's choice is the candidate of least rmse_cost_adjusted.
2. The held-out RMSE on W, by report_candidate_designs given one pairing (MatchedPairsRMSE: per simulation i a
   fair coin per pair from seed i, the treated unit's spend raised in proportion to its spend on W so that the
   expected total change is the budget, and the Trimmed Match estimate on W's levels), for the chosen candidate,
   the full pairing, and each design given for the window. A unit of several geos is summed by day into one
   unit with an id of its own, so it is randomized whole.
3. With "did" among the spec's "measures" (default ["levels"]), the same held-out RMSE with each unit's response on
   W less its mean daily response over the days before s (one constant added to every unit so that no response is
   negative, as the reference clamps simulated responses at 0; it cancels in every pair's contrast). A pair's
   response contrast over W is then its difference-in-differences contrast, and the reference's own simulation and
   Trimmed Match estimate run on it unchanged.

Printed as JSON."""
import json
import platform
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
from trimmed_match.design import trimmed_match_design as tmd
from trimmed_match.design.common_classes import GeoXType, TimeWindow

warnings.filterwarnings("ignore")
clone, path = sys.argv[1], sys.argv[2]
with open(path) as f:
    spec = json.load(f)
df = pd.read_csv(f"{clone}/trimmed_match/example_datasets/example_data_for_design.csv", parse_dates=["date"])
first = df.date.min()
budget = float(spec["budget"])
measures = spec.get("measures", ["levels"])
SIMULATIONS = 200
DAY = pd.Timedelta(days=1)


def _row(r) -> dict:
    return {"num_pairs": int(r.num_pairs), "rmse": float(r.rmse), "rmse_std": float(r.rmse_std),
            "std": float(r["std"]), "bias": float(r.bias), "trim_rate": float(r.trim_rate),
            "experiment_spend": float(r.experiment_spend), "rmse_cost_adjusted": float(r.rmse_cost_adjusted)}


def _heldout(data: pd.DataFrame, table: pd.DataFrame, s, e) -> dict:
    design = tmd.TrimmedMatchGeoXDesign(
        GeoXType.HOLD_BACK, pretest_data=data[data.date <= e],
        time_window_for_design=TimeWindow(first, e), time_window_for_eval=TimeWindow(s, e),
        response="response", spend_proxy="cost", pairs=[table.reset_index(drop=True)])
    res, _ = design.report_candidate_designs(budget_list=[budget], iroas_list=[0.0], num_simulations=SIMULATIONS)
    return _row(res.iloc[0])


def _did(data: pd.DataFrame, s) -> pd.DataFrame:
    """``data`` with each unit's response from ``s`` on less its mean daily response before ``s``, plus the largest
    such mean, so that no response is negative."""
    base = data[data.date < s].groupby("geo").response.mean()
    out = data.copy()
    after = out.date >= s
    out.loc[after, "response"] = out.loc[after, "response"] - out.loc[after, "geo"].map(base) + float(base.max())
    return out


def _measured(data: pd.DataFrame, table: pd.DataFrame, s, e) -> dict:
    return {m: _heldout(data if m == "levels" else _did(data, s), table, s, e) for m in measures}


def _units(pairs) -> tuple:
    """Data summed into one unit per listed set of geos, with ids 10**6 + 2k and 10**6 + 2k + 1, and the pairs."""
    rows, table = [], []
    for k, (a, b) in enumerate(pairs):
        ids = (10 ** 6 + 2 * k, 10 ** 6 + 2 * k + 1)
        for uid, geos in zip(ids, (a, b)):
            part = df[df.geo.isin([int(g) for g in geos])].groupby("date", as_index=False)[["response", "cost"]].sum()
            part["geo"] = uid
            rows.append(part)
        table.append({"geo1": ids[0], "geo2": ids[1], "pair": k + 1})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(table)


out = []
for start in spec["windows"]:
    s = pd.Timestamp(start)
    e = s + 27 * DAY
    sel = tmd.TrimmedMatchGeoXDesign(
        GeoXType.HOLD_BACK, pretest_data=df[df.date < s],
        time_window_for_design=TimeWindow(first, s - DAY), time_window_for_eval=TimeWindow(s - 28 * DAY, s - DAY),
        response="response", spend_proxy="cost")
    res, _ = sel.report_candidate_designs(budget_list=[budget], iroas_list=[0.0], use_cross_validation=True,
                                          num_simulations=SIMULATIONS)
    chosen = int(res.loc[res.rmse_cost_adjusted.idxmin(), "pair_index"])
    full, pick = sel.pairs[0], sel.pairs[chosen]
    heldout = {"reference_chosen": _measured(df, pick[["geo1", "geo2", "pair"]], s, e),
               "reference_full": _measured(df, full[["geo1", "geo2", "pair"]], s, e)}
    for name, pairs in spec.get("designs", {}).get(start, {}).items():
        data, table = _units(pairs)
        heldout[name] = _measured(data, table, s, e)
    out.append({"window": start, "chosen_index": chosen,
                "selection": [{"pair_index": int(r.pair_index), **_row(r)} for _, r in res.iterrows()],
                "chosen_pairs": [[int(a), int(b)] for a, b in zip(pick.geo1, pick.geo2)],
                "full_pairs": [[int(a), int(b)] for a, b in zip(full.geo1, full.geo2)],
                "heldout": heldout})

commit = subprocess.run(["git", "-C", clone, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
json.dump({"windows": out, "budget": budget, "simulations": SIMULATIONS, "measures": measures, "provenance": {
    "commit": commit, "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}},
    sys.stdout)
