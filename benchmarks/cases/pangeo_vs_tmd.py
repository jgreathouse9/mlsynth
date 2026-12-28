"""Cross-validation on public data: PANGEO's designs against Trimmed Match Design's cross-validated pairs, every
design scored by the reference's own measure on windows held out from both, at the same budget.

The reference is google/trimmed_match (Chen, Longfils and Remy, "Trimmed Match Design for randomized paired geo
experiments", arXiv:2105.07060; commit 0be855234ee3a589eaddc8b945e2a0d924ad8791), run live and unmodified in its own
environment (``benchmarks/reference/trimmed_match/install.sh``) by ``holdout.py``. It scores a design with
``report_candidate_designs``: ``MatchedPairsRMSE`` draws a fair coin per pair from seed i in simulation i of 200,
gives the treated unit a hold-back spend change in proportion to its spend on the window so that the expected total
change is the budget, and takes the RMSE around a hypothesized iROAS of 0 of the Trimmed Match estimate (Chen and Au
2022, maximum trim rate 0.10). Its design colab chooses, by cross validation on the four weeks before the test, the
candidate (the full pairing less its 1, 2, ... most distant pairs) of least ``rmse_cost_adjusted``, the RMSE over the
candidate's share of the window's total spend.

Data: ``example_data_for_design.csv`` from the pinned clone (Apache 2.0), 174 geos over the 364 days of 2020. Six
test windows, the 28 days from weeks 28, 32, ..., 48 (the last is the colab's evaluation window), each design made
from the days before its window only; budget 300000, the colab's. Four designs per window: the colab's choice and
the full pairing, from the reference run; PANGEO's pairs at its defaults on the weekly sums before the cut
(``max_supergeo_size=1``), designed live; and PANGEO's supergeos (``max_supergeo_size=2``) from its certified search
at the defaults, pinned in ``benchmarks/reference/pangeo_vs_tmd/certified_designs.json`` (``regenerate``, 51 to 66
minutes a window). A half of two geos is summed by day into one unit, so the reference randomizes it whole and the
budget meets the same total spend. Two measures: the reference's, Trimmed Match on the window's levels; and the same
on each unit's response less its mean daily response before the window, so that a pair's contrast is its
difference-in-differences contrast, the one PANGEO's estimate is built from.

What ``run()`` checks, every value pinned:

1. The pinned designs, without PANGEO's search: each covers the 174 geos once with halves of one or two geos, in
   canonical order; its cost, rescored here from centred rows in two passes, matches the pinned cost; its lower
   bound lies at or below its cost and at or below the live pairs' cost (a pairing is a design the bound covers);
   the pinned gap is the cost less the bound over the cost; and its estimation window is the live fit's. In-sample
   the supergeo designs cost 0.093 to 0.122 of the pairs'.
2. The held-out RMSE pooled over the windows (root mean square), per design and measure. Under levels: the colab's
   choice 0.118, PANGEO's pairs 0.149, the full pairing 0.324, the supergeos 2.886. Under difference-in-differences:
   0.114, 0.151, 0.311 and 0.501. PANGEO's pairs keep every geo, and on the colab's own criterion, the cost-adjusted
   RMSE, they are 0.874 (levels) and 0.915 (difference-in-differences) of the colab's choice.
   The supergeos' RMSE is 19.4 times the pairs' under levels and 3.31 times under difference-in-differences, and
   above it in every window, against an in-sample cost near a tenth of theirs.
3. Diagnostics computed here from the windows' contrasts D_k, without the reference. Untrimmed (eq. (3) of Chen,
   Doudchenko, Jiang, Stein and Ying 2023, arXiv:2301.12044v1, section 2, p. 8: sqrt(sum_k D_k^2) / B), the
   supergeos spread 3.59 times as wide as the pairs under levels and 1.05 times under difference-in-differences.
   Across supergeo groups the levels contrast correlates at least 0.88 with the halves' gap in level before the
   window, a gap the default objective (each geo's mean removed) does not see. The reference trims at most K // 10
   units from each end of K: the 8 largest of the pairs' difference-in-differences contrasts carry at least 0.995
   of sum_k D_k^2 in every window, the 4 largest supergeo contrasts as little as 0.83.

Tolerances: the case is deterministic (seeded coins, an exact pairing, pinned supergeo designs, the reference's
own simulation), so held-out values and diagnostics are pinned to 1e-6 absolute, far above rounding and far below
any change of design; counts exactly; the rescored cost and the gap identity to 1e-9 relative.

``python benchmarks/cases/pangeo_vs_tmd.py`` prints the table per window, design and measure, the diagnostics and
the pinned certificates; ``--designs [CUT ...]`` designs the supergeos again and rewrites the pinned file.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.compare import BenchmarkSkipped

_ROOT = Path(__file__).resolve().parents[2]
_REF = _ROOT / "benchmarks" / "reference" / "trimmed_match"
_PINNED = _ROOT / "benchmarks" / "reference" / "pangeo_vs_tmd" / "certified_designs.json"
CUTS = (28, 32, 36, 40, 44, 48)        # weeks; each test window is the four weeks from its cut, 48 is the colab's
BUDGET = 300000.0                      # the design colab's budget
DESIGNS = ("reference_chosen", "reference_full", "pangeo_q1", "pangeo_q2")
MEASURES = ("levels", "did")           # Trimmed Match on the window's levels; on difference-in-differences contrasts
_cache: dict = {}


def _weekly() -> pd.DataFrame:
    """The design data summed to weeks: one row per geo and week, weeks 0 to 51 (week 48 starts 2020-12-02)."""
    if "weekly" not in _cache:
        from benchmarks.reference.clone_trimmed_match import ensure_clone

        clone = ensure_clone()                     # skips without git or network
        d = pd.read_csv(clone / "trimmed_match" / "example_datasets" / "example_data_for_design.csv",
                        parse_dates=["date"])
        d["week"] = (d["date"] - d["date"].min()).dt.days // 7
        w = d.groupby(["geo", "week"], as_index=False)["response"].sum()
        w["arm"] = "A"
        _cache["weekly"] = w
    return _cache["weekly"]


def _start(cut: int) -> str:
    """The first day of week ``cut``, the test window's first day."""
    return str((pd.Timestamp("2020-01-01") + pd.Timedelta(days=7 * cut)).date())


def _fit(cut: int, Q: int, **extra):
    """PANGEO on the weeks before ``cut``, supergeo halves of at most ``Q`` geos, at its defaults but for
    ``refit_design=False``: the design is made on the first 70% of those weeks, the ones the case scores its cost on."""
    from mlsynth import PANGEO

    W = _weekly()
    cfg = dict(df=W[W.week < cut], outcome="response", unitid="geo", time="week", arm="arm",
               max_supergeo_size=Q, compute_power=False, display_graphs=False, refit_design=False)
    cfg.update(extra)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO(cfg).fit()


def _groups(res) -> list:
    """An arm's design as groups of geo ids, ``[[half, half], ...]``, in a canonical order: each half sorted, the half
    holding the group's smallest geo first, the groups by that geo. The reference's coins are drawn per pair in
    table order, so a canonical order makes the held-out RMSE a function of the design alone."""
    return _canonical([[p.treatment, p.control] for p in res.arm_designs["A"].pairs])


def _canonical(groups) -> list:
    out = []
    for a, b in groups:
        a, b = sorted(int(g) for g in a), sorted(int(g) for g in b)
        out.append([a, b] if a[0] < b[0] else [b, a])
    return sorted(out, key=lambda g: g[0][0])


def _q1(cut: int) -> dict:
    """PANGEO's pairs (Q = 1) at ``cut``, live: the groups, the design's cost and the estimation window."""
    if ("q1", cut) not in _cache:
        res = _fit(cut, 1)
        _cache[("q1", cut)] = dict(groups=_groups(res), cost=float(res.arm_designs["A"].total_gap_variance),
                                   n_estimation=int(res.metadata["n_estimation"]))
    return _cache[("q1", cut)]


def _paths(cut: int, n_estimation: int):
    """The estimation window's weekly paths, one row per geo, and each geo's row."""
    W = _weekly()
    Y = W[W.week < n_estimation].pivot(index="geo", columns="week", values="response")
    if Y.shape[1] != n_estimation or n_estimation >= cut:  # pragma: no cover - defensive
        raise RuntimeError("the estimation window is not the first weeks before the cut")
    return Y.to_numpy(float), {int(g): i for i, g in enumerate(Y.index)}


def _split_cost(X: np.ndarray, a: list, b: list) -> float:
    """One split's cost, scored here without PANGEO's code: the halves' gap from centred rows (each geo's mean over
    the window removed, two passes), its mean removed, squared and summed."""
    Xc = X - X.mean(axis=1, keepdims=True)
    r = Xc[a].mean(axis=0) - Xc[b].mean(axis=0)
    r = r - r.mean()
    return float(r @ r)


def _design_cost(groups, X: np.ndarray, row: dict) -> float:
    return float(sum(_split_cost(X, [row[g] for g in a], [row[g] for g in b]) for a, b in groups))


def _cover_ok(groups, geos, Q: int) -> bool:
    """Every geo in exactly one half, every half of 1 to Q geos."""
    flat = sorted(g for grp in groups for half in grp for g in half)
    return flat == sorted(geos) and all(1 <= len(h) <= Q for grp in groups for h in grp)


def _certified() -> dict:
    """The pinned Q = 2 designs, by window start."""
    if "certified" not in _cache:
        _cache["certified"] = json.loads(_PINNED.read_text())
    return _cache["certified"]


def _validate() -> dict:
    """The pinned designs checked without PANGEO's search: each a cover of the 174 geos by groups with halves of one
    or two geos, its cost rescored on the estimation window (which must be the live fit's), its lower bound at or
    below its cost and at or below the live pairs' cost (pairs are a Q = 2 design, so the optimum is at most theirs),
    and the gap identity."""
    pinned = _certified()["designs"]
    geos = sorted(int(g) for g in _weekly().geo.unique())
    cover, window, cost_err, bound_ok, gap_err, below_q1 = True, True, 0.0, True, 0.0, []
    for cut in CUTS:
        p, q1 = pinned[_start(cut)], _q1(cut)
        cover &= _cover_ok(p["groups"], geos, 2) and p["groups"] == _canonical(p["groups"])
        window &= p["n_estimation"] == q1["n_estimation"]
        X, row = _paths(cut, q1["n_estimation"])
        cost_err = max(cost_err, abs(_design_cost(p["groups"], X, row) / p["cost"] - 1.0))
        bound_ok &= p["bound"] <= p["cost"] * (1.0 + 1e-12) and p["bound"] <= q1["cost"] * (1.0 + 1e-12)
        gap_err = max(gap_err, abs((p["cost"] - p["bound"]) / p["cost"] - p["gap"]))
        below_q1.append(p["cost"] / q1["cost"])
    return dict(cover=cover, window=window, cost_err=cost_err, bound_ok=bound_ok, gap_err=gap_err,
                cost_over_q1=below_q1)


def _reference() -> dict:
    """google/trimmed_match's cross-validated design and the held-out RMSE of every design, by window start, from
    ``holdout.py`` in the reference environment; skips when that environment is not built."""
    if "reference" not in _cache:
        if subprocess.run(["bash", str(_REF / "run.sh")], capture_output=True).returncode == 3:
            # run.sh checks for the environment before it reads a script name, so this skips before any design
            raise BenchmarkSkipped("trimmed_match reference environment missing: run "
                                   "benchmarks/reference/trimmed_match/install.sh")
        pinned = _certified()["designs"]
        spec = {"windows": [_start(c) for c in CUTS], "budget": BUDGET, "measures": list(MEASURES),
                "designs": {_start(c): {"pangeo_q1": _q1(c)["groups"], "pangeo_q2": pinned[_start(c)]["groups"]}
                            for c in CUTS}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            path.write_text(json.dumps(spec))
            out = subprocess.run(["bash", str(_REF / "run.sh"), "holdout.py", str(path)],
                                 capture_output=True, text=True)
        if out.returncode == 3:
            raise BenchmarkSkipped(out.stderr.strip())
        if out.returncode != 0:
            raise RuntimeError(f"trimmed_match reference failed: {out.stderr.strip()[-500:]}")
        _cache["reference"] = {w["window"]: w for w in json.loads(out.stdout)["windows"]}
    return _cache["reference"]


def _table() -> pd.DataFrame:
    """One row per window, design and measure: pairs, held-out RMSE, its simulation standard error and the
    cost-adjusted RMSE."""
    ref = _reference()
    rows = []
    for cut in CUTS:
        w = ref[_start(cut)]
        for name in DESIGNS:
            for m in MEASURES:
                h = w["heldout"][name][m]
                rows.append(dict(window=_start(cut), design=name, measure=m, pairs=h["num_pairs"], rmse=h["rmse"],
                                 rmse_std=h["rmse_std"], rmse_cost_adjusted=h["rmse_cost_adjusted"],
                                 trim_rate=h["trim_rate"]))
    return pd.DataFrame(rows)


def _pooled(t: pd.DataFrame, col: str, measure: str) -> dict:
    """Root mean square over the windows, per design."""
    return {d: float(np.sqrt(np.mean(np.square(t.loc[(t.design == d) & (t.measure == measure), col]))))
            for d in DESIGNS}


def _contrasts(groups, cut: int) -> tuple:
    """Each group's response contrast on the test window, its first half's response summed over the four weeks from
    ``cut`` less its second half's, and the same contrast's level before ``cut`` (each half's mean weekly response
    over the weeks before the cut, times four). Their difference is the group's difference-in-differences contrast,
    the one the "did" measure gives the reference."""
    if "wide" not in _cache:
        _cache["wide"] = _weekly().pivot(index="geo", columns="week", values="response")
    Y = _cache["wide"]
    test, pre = Y.loc[:, cut:cut + 3].sum(axis=1), 4.0 * Y.loc[:, :cut - 1].mean(axis=1)
    lev = np.array([test[a].sum() - test[b].sum() for a, b in groups])
    gap = np.array([pre[a].sum() - pre[b].sum() for a, b in groups])
    return lev, gap


def _diagnostics() -> pd.DataFrame:
    """One row per window, design and measure, computed here from the groups' contrasts D_k on the test window:
    eq. (3)'s untrimmed spread sqrt(sum_k D_k^2) / B; the share of sum_k D_k^2 that the K // 10 largest carry, the
    most the reference trims from each end of K units at its maximum trim rate of 0.10; and the correlation across
    groups of the levels contrast with its level before the cut."""
    ref, pinned, rows = _reference(), _certified()["designs"], []
    for cut in CUTS:
        w = ref[_start(cut)]
        designs = {"reference_chosen": [[[a], [b]] for a, b in w["chosen_pairs"]],
                   "reference_full": [[[a], [b]] for a, b in w["full_pairs"]],
                   "pangeo_q1": _q1(cut)["groups"], "pangeo_q2": pinned[_start(cut)]["groups"]}
        for name, groups in designs.items():
            lev, gap = _contrasts(groups, cut)
            corr = float(np.corrcoef(lev, gap)[0, 1])
            for m, D in (("levels", lev), ("did", lev - gap)):
                D2 = np.sort(D ** 2)[::-1]
                rows.append(dict(window=_start(cut), design=name, measure=m, groups=len(groups),
                                 untrimmed=float(np.sqrt(D2.sum()) / BUDGET),
                                 top_share=float(D2[:len(groups) // 10].sum() / D2.sum()), gap_corr=corr))
    return pd.DataFrame(rows)


def run() -> dict:
    t = _table()                                   # skips without the reference environment
    v = _validate()
    g = _diagnostics()
    out = {}
    for m in MEASURES:
        rmse, adj = _pooled(t, "rmse", m), _pooled(t, "rmse_cost_adjusted", m)
        raw = _pooled(g, "untrimmed", m)
        by = t[t.measure == m].pivot(index="window", columns="design", values="rmse")
        out.update({f"{m}_pooled_rmse_{d}": rmse[d] for d in DESIGNS})
        out.update({
            f"{m}_pooled_cost_adjusted_reference_chosen": adj["reference_chosen"],
            f"{m}_q1_over_reference_chosen_cost_adjusted": adj["pangeo_q1"] / adj["reference_chosen"],
            f"{m}_q2_over_q1": rmse["pangeo_q2"] / rmse["pangeo_q1"],
            f"{m}_untrimmed_q2_over_q1": raw["pangeo_q2"] / raw["pangeo_q1"],
            f"{m}_windows_q1_below_reference_full": float((by.pangeo_q1 < by.reference_full).sum()),
            f"{m}_windows_q2_below_q1": float((by.pangeo_q2 < by.pangeo_q1).sum()),
        })
    did, lev = g[g.measure == "did"], g[g.measure == "levels"]
    out.update({
        "did_top_share_q1_min": float(did.loc[did.design == "pangeo_q1", "top_share"].min()),
        "did_top_share_q2_min": float(did.loc[did.design == "pangeo_q2", "top_share"].min()),
        "levels_gap_corr_q2_min": float(lev.loc[lev.design == "pangeo_q2", "gap_corr"].min()),
    })
    out.update({
        "reference_chosen_pairs_mean": float(t.loc[(t.design == "reference_chosen") & (t.measure == "levels"),
                                                   "pairs"].mean()),
        "certified_cover_ok": float(v["cover"]),
        "certified_window_ok": float(v["window"]),
        "certified_cost_max_rel_err": v["cost_err"],
        "certified_bounds_valid": float(v["bound_ok"]),
        "certified_gap_identity_err": v["gap_err"],
        "certified_cost_over_q1_max": float(max(v["cost_over_q1"])),
    })
    return out


def comparison() -> dict:
    """The held-out table, window by window, the contrasts' diagnostics and the pinned designs' certificates."""
    t = _table()
    pinned = _certified()
    return {
        "rows": t.round(6).to_dict(orient="records"),
        "diagnostics": _diagnostics().round(6).to_dict(orient="records"),
        "certificates": {s: {k: d[k] for k in ("cost", "bound", "gap", "search", "seconds")}
                         for s, d in pinned["designs"].items()},
        "mlsynth_call": {"estimator": "PANGEO", "config": {"max_supergeo_size": [1, 2], "time": "week"}},
        "reference": {"impl": "google/trimmed_match TrimmedMatchGeoXDesign.report_candidate_designs "
                              "(live, own environment, C++ core compiled without Bazel)",
                      "version": "commit 0be855234ee3a589eaddc8b945e2a0d924ad8791"},
    }


def regenerate(cuts, path: Path = _PINNED) -> dict:
    """Design every window again with PANGEO at Q = 2 and its defaults (the certified search past the column limit)
    and write the pinned file. About an hour per window on one core."""
    designs = {}
    for cut in cuts:
        t0 = time.time()
        res = _fit(cut, 2)
        rep = res.mip_reports["A"]
        designs[_start(cut)] = dict(
            cut=cut, n_estimation=int(res.metadata["n_estimation"]), groups=_groups(res),
            cost=float(res.arm_designs["A"].total_gap_variance), bound=float(rep.dual_bound),
            gap=float(rep.proven_gap), status=str(rep.status), search=str(rep.search),
            seconds=round(time.time() - t0, 1))
    commit = subprocess.run(["git", "-C", str(_ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    import numba
    import scipy
    out = {"provenance": {"mlsynth_commit": commit, "python": platform.python_version(), "numpy": np.__version__,
                          "scipy": scipy.__version__, "numba": numba.__version__,
                          "data": "google/trimmed_match 0be855234ee3a589eaddc8b945e2a0d924ad8791 "
                                  "trimmed_match/example_datasets/example_data_for_design.csv, summed to weeks"},
           "designs": designs}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    return out


EXPECTED = {
    "levels_pooled_rmse_reference_chosen": (0.118030519, 1e-6),
    "levels_pooled_rmse_reference_full": (0.324190841, 1e-6),
    "levels_pooled_rmse_pangeo_q1": (0.148783908, 1e-6),
    "levels_pooled_rmse_pangeo_q2": (2.886061058, 1e-6),
    "levels_pooled_cost_adjusted_reference_chosen": (0.17025798, 1e-6),
    "levels_q1_over_reference_chosen_cost_adjusted": (0.873873331, 1e-6),
    "levels_q2_over_q1": (19.397669359, 1e-6),
    "levels_untrimmed_q2_over_q1": (3.593212735, 1e-6),
    "levels_windows_q1_below_reference_full": (4.0, 0.0),
    "levels_windows_q2_below_q1": (0.0, 0.0),
    "did_pooled_rmse_reference_chosen": (0.114245174, 1e-6),
    "did_pooled_rmse_reference_full": (0.311443776, 1e-6),
    "did_pooled_rmse_pangeo_q1": (0.151108224, 1e-6),
    "did_pooled_rmse_pangeo_q2": (0.500834741, 1e-6),
    "did_pooled_cost_adjusted_reference_chosen": (0.165133829, 1e-6),
    "did_q1_over_reference_chosen_cost_adjusted": (0.915065224, 1e-6),
    "did_q2_over_q1": (3.314410879, 1e-6),
    "did_untrimmed_q2_over_q1": (1.051110541, 1e-6),
    "did_windows_q1_below_reference_full": (6.0, 0.0),
    "did_windows_q2_below_q1": (0.0, 0.0),
    "did_top_share_q1_min": (0.995076007, 1e-6),
    "did_top_share_q2_min": (0.829517301, 1e-6),
    "levels_gap_corr_q2_min": (0.881098915, 1e-6),
    "reference_chosen_pairs_mean": (71.5, 0.0),
    "certified_cover_ok": (1.0, 0.0),
    "certified_window_ok": (1.0, 0.0),
    "certified_cost_max_rel_err": (0.0, 1e-9),
    "certified_bounds_valid": (1.0, 0.0),
    "certified_gap_identity_err": (0.0, 1e-9),
    "certified_cost_over_q1_max": (0.1217671, 1e-6),
}


if __name__ == "__main__":                         # pragma: no cover - prints the table, or regenerates designs
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--designs", nargs="*", type=int, metavar="CUT",
                    help="design these cut-offs again with PANGEO (all six if none given) and rewrite the pinned "
                         "file; about an hour per cut-off")
    args = ap.parse_args()
    if args.designs is not None:
        regenerate(tuple(args.designs) or CUTS)
    print(json.dumps(comparison(), indent=1))
