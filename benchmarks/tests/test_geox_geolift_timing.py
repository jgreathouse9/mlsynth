"""The GeoLift timing pin's arithmetic, with R and GEOX stubbed out.

The case itself needs R and runs in the daily benchmark job. What it computes
from the two timings and the two shortlists is tested here, where it runs on
every pull request: the parse of timing.R's output, the skip contract with
timing.sh, the ratio taken over every arm, and the row agreement that keeps a
fast run from passing while it computes something else.
"""
from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.cases import geox_augsynth_geolift_timing as case
from benchmarks.compare import BenchmarkSkipped, compare

ARMS = ("block_0", "block_1", "iid_0", "iid_1")

R_OUTPUT = "\n".join([
    "time\tblock_0\t18.7420\t19.1000,18.7420",
    "best\tblock_0\tchicago, portland\t15\t1\t0.10000000000000001\t64563.75",
    "best\tblock_0\tchicago, houston, portland\t10\t5\t0.10000000000000001\t75389.25",
    "time\tblock_1\t12.2650\t12.2650",
    "best\tblock_1\tchicago, portland\t15\t1\t0.10000000000000001\t64563.75",
    "time\tiid_0\t19.6760\t19.6760",
    "best\tiid_0\tchicago, portland\t15\t2\t0.050000000000000003\t32281.875",
    "time\tiid_1\t13.3470\t13.3470",
    "session\tR\tR version 4.3.3 (2024-02-29)",
    "session\taugsynth\t0.2.0",
    "",
])


def _table(rows):
    return pd.DataFrame(rows, columns=["location", "duration", "rank", "mde",
                                       "investment"])


# --- parse -------------------------------------------------------------------

def test_the_parse_reads_every_arm_its_fastest_run_and_its_table():
    out = case.parse_timing(R_OUTPUT)
    assert set(out["time"]) == set(ARMS)
    assert out["time"]["block_0"] == pytest.approx(18.742)
    assert out["runs"]["block_0"] == pytest.approx([19.1, 18.742])
    b0 = out["best"]["block_0"]
    assert list(b0.columns) == ["location", "duration", "rank", "mde", "investment"]
    assert b0["location"].tolist() == ["chicago, portland",
                                       "chicago, houston, portland"]
    assert b0["duration"].tolist() == [15, 10] and b0["rank"].tolist() == [1, 5]
    assert b0["mde"].tolist() == pytest.approx([0.1, 0.1])
    assert out["best"]["iid_1"].empty
    assert out["session"]["augsynth"] == "0.2.0"


def test_an_arm_without_a_time_is_refused():
    text = "\n".join(l for l in R_OUTPUT.splitlines() if not l.startswith("time\tiid_1"))
    with pytest.raises(RuntimeError, match="iid_1"):
        case.parse_timing(text)


def test_an_unknown_line_is_refused():
    with pytest.raises(RuntimeError, match="unrecognised"):
        case.parse_timing(R_OUTPUT + "warning\tsomething\n")


# --- the reference's process --------------------------------------------------

def _completed(code, out="", err=""):
    return SimpleNamespace(returncode=code, stdout=out, stderr=err)


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    monkeypatch.setattr(case, "_cache", {})


def test_a_missing_reference_is_a_skip(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _completed(
        3, err="geox_geolift timing: Rscript is not installed"))
    with pytest.raises(BenchmarkSkipped, match="Rscript is not installed"):
        case._reference()


def test_a_failing_reference_is_an_error_not_a_skip(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _completed(
        1, err="Error in GeoLiftMarketSelection: boom"))
    with pytest.raises(RuntimeError, match="boom"):
        case._reference()


def test_the_reference_runs_on_one_thread(monkeypatch):
    seen = {}

    def run(cmd, **kw):
        seen.update(kw["env"])
        return _completed(0, out=R_OUTPUT)

    monkeypatch.setattr(subprocess, "run", run)
    case._reference()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert seen[var] == "1"


# --- the ratio ----------------------------------------------------------------

@settings(max_examples=200, deadline=None)
@given(ref=st.lists(st.floats(0.1, 100.0), min_size=4, max_size=4),
       ours=st.lists(st.floats(0.01, 100.0), min_size=4, max_size=4))
def test_the_ratio_is_the_slowest_arm_relative_to_the_reference(ref, ours):
    r = dict(zip(ARMS, ref))
    o = dict(zip(ARMS, ours))
    ratios = case.time_ratios(o, r)
    assert set(ratios) == set(ARMS)
    assert max(ratios.values()) == pytest.approx(max(a / b for a, b in zip(ours, ref)))
    # the pin fails exactly when some arm is slower than the reference
    ok, _ = compare({"max_time_ratio": max(ratios.values())},
                    {"max_time_ratio": case.EXPECTED["max_time_ratio"]})
    assert ok == all(a <= b for a, b in zip(ours, ref))


def test_an_arm_timed_on_one_side_only_is_refused():
    with pytest.raises(RuntimeError, match="iid_1"):
        case.time_ratios({a: 1.0 for a in ARMS[:3]}, {a: 1.0 for a in ARMS})


# --- agreement ----------------------------------------------------------------

GOLD = _table([("chicago, portland", 15, 1, 0.1, 64563.75),
               ("chicago, houston, portland", 10, 5, 0.1, 75389.25),
               ("chicago, cincinnati, houston, portland", 15, 1, 0.05, 74118.375)])


def test_identical_tables_agree_on_every_row():
    assert case.rows_equal(GOLD, GOLD.copy()) == len(GOLD)


def test_row_order_does_not_matter():
    assert case.rows_equal(GOLD, GOLD.iloc[::-1].reset_index(drop=True)) == len(GOLD)


@pytest.mark.parametrize("column, value", [
    ("rank", 2), ("duration", 10), ("mde", 0.15), ("investment", 64563.76),
    ("location", "chicago, dallas")])
def test_a_row_that_differs_in_any_field_does_not_agree(column, value):
    """A changed row is a reference row not reproduced and a row the reference
    does not have, so it counts against both."""
    other = GOLD.copy()
    other.loc[0, column] = value
    assert case.rows_equal(GOLD, other) == len(GOLD) - 2


def test_a_missing_or_extra_row_does_not_agree():
    assert case.rows_equal(GOLD, GOLD.iloc[:2]) == 2
    extra = pd.concat([GOLD, _table([("chicago, miami", 10, 7, 0.2, 1.0)])])
    # an extra row on one side is a disagreement: the count is of the reference's
    # rows matched, and a table that adds a design is not the reference's table
    assert case.rows_equal(GOLD, extra) == len(GOLD) - 1


def test_the_committed_gold_agrees_with_itself():
    for w in (0, 1):
        gold = case.gold_best(w)
        assert len(gold) > 0
        assert case.rows_equal(gold, gold) == len(gold)


# --- the run, with both sides stubbed -------------------------------------------

def test_run_reports_the_pinned_quantities(monkeypatch):
    ref_best = {f"block_{w}": case.gold_best(w) for w in (0, 1)}
    ref_best.update({f"iid_{w}": case.gold_best(w) for w in (0, 1)})
    monkeypatch.setattr(case, "_reference", lambda: {
        "time": {a: 10.0 for a in ARMS}, "runs": {a: [10.0] for a in ARMS},
        "best": ref_best, "session": {}})
    monkeypatch.setattr(case, "_ours", lambda: {
        "time": {a: 2.0 for a in ARMS}, "cold": 3.0,
        "best": {a: t.copy() for a, t in ref_best.items()}})
    out = case.run()
    assert out["max_time_ratio"] == pytest.approx(0.2)
    assert out["cold_time_ratio"] == pytest.approx(0.3)
    n = len(case.gold_best(0)) + len(case.gold_best(1))
    assert out["block_rows_reference_equal_gold"] == n
    assert out["block_rows_ours_equal_reference"] == n
    ok, report = compare(out, case.EXPECTED)
    assert ok, report


@pytest.mark.parametrize("slow, cold, key", [
    ("iid_1", 3.0, "max_time_ratio"),
    (None, 10.5, "cold_time_ratio"),
])
def test_run_fails_the_pin_when_one_arm_or_the_first_call_is_slower(
        monkeypatch, slow, cold, key):
    ref_best = {f"{c}_{w}": case.gold_best(w) for c in ("block", "iid") for w in (0, 1)}
    times = {a: 2.0 for a in ARMS}
    if slow:
        times[slow] = 10.5
    monkeypatch.setattr(case, "_reference", lambda: {
        "time": {a: 10.0 for a in ARMS}, "runs": {a: [10.0] for a in ARMS},
        "best": ref_best, "session": {}})
    monkeypatch.setattr(case, "_ours", lambda: {
        "time": times, "cold": cold,
        "best": {a: t.copy() for a, t in ref_best.items()}})
    ok, report = compare(case.run(), case.EXPECTED)
    assert not ok and f"FAIL  {key}" in report
    assert report.count("FAIL") == 1


def test_run_fails_when_the_timed_run_is_not_the_references(monkeypatch):
    ref_best = {f"{c}_{w}": case.gold_best(w) for c in ("block", "iid") for w in (0, 1)}
    ours_best = {a: t.copy() for a, t in ref_best.items()}
    ours_best["block_1"].loc[0, "rank"] += 1
    monkeypatch.setattr(case, "_reference", lambda: {
        "time": {a: 10.0 for a in ARMS}, "runs": {a: [10.0] for a in ARMS},
        "best": ref_best, "session": {}})
    monkeypatch.setattr(case, "_ours", lambda: {
        "time": {a: 2.0 for a in ARMS}, "cold": 3.0, "best": ours_best})
    ok, report = compare(case.run(), case.EXPECTED)
    assert not ok and "FAIL  block_rows_ours_equal_reference" in report


# --- GEOX's side ----------------------------------------------------------------

@pytest.mark.parametrize("dtw", [0, 1])
def test_the_timed_fit_is_geolifts_block_shortlist(dtw):
    """The call the case times reproduces the committed BestMarkets, so the
    agreement row can be met on the daily run, and a GEOX change that broke it
    fails here, on the pull request, before it reaches the timing job."""
    df = pd.read_csv(case._ROOT / "basedata" / "geolift_market_data.csv")
    gold = case.gold_best(dtw)
    assert case.rows_equal(gold, case._fit(df, f"block_{dtw}")) == len(gold)


def test_ours_times_every_arm_after_a_warm_up_and_keeps_the_fastest(monkeypatch):
    calls = []
    durations = {"block_0": [5, 3, 4], "block_1": [2, 2, 1],
                 "iid_0": [6, 7, 6], "iid_1": [3, 1, 2]}
    elapsed = {a: iter(d) for a, d in durations.items()}
    now = {"t": 0.0}

    def fit(df, arm):
        calls.append(arm)
        if len(calls) > 1:              # the first call is the warm-up
            now["t"] += next(elapsed[arm])
        else:
            now["t"] += 9
        return case.gold_best(1)

    monkeypatch.setattr(case, "_fit", fit)
    monkeypatch.setattr(case.time, "perf_counter", lambda: now["t"])
    out = case._ours()
    assert calls == ["block_0"] + [a for a in ARMS for _ in range(case._ROUNDS)]
    assert out["cold"] == 9
    assert out["time"] == {a: min(d) for a, d in durations.items()}
    assert set(out["best"]) == set(ARMS)
    assert case._ours() is out          # cached: the comparison reuses the run


# --- timing.sh's skip contract ----------------------------------------------------

def _path_with(tmp_path, tools, extra=None):
    """A PATH holding only ``tools`` (linked from the system's), plus scripts."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for t in tools:
        (bindir / t).symlink_to(shutil.which(t))
    for name, body in (extra or {}).items():
        script = bindir / name
        script.write_text("#!/bin/sh\n" + body)
        script.chmod(0o755)
    return str(bindir)


def _timing_sh(path, tmp_path):
    return subprocess.run(
        [shutil.which("bash"), str(case._REF / "timing.sh"), "1"],
        capture_output=True, text=True,
        env={"PATH": path, "MLSYNTH_GEOLIFT_CACHE": str(tmp_path / "cache")})


def test_timing_sh_skips_without_r(tmp_path):
    out = _timing_sh(_path_with(tmp_path, ["dirname", "git", "mkdir"]), tmp_path)
    assert out.returncode == 3, out.stderr
    assert "Rscript is not installed" in out.stderr


def test_timing_sh_skips_when_a_package_is_missing(tmp_path):
    path = _path_with(tmp_path, ["dirname", "git", "mkdir"],
                      {"Rscript": 'printf "dtw"\n'})
    out = _timing_sh(path, tmp_path)
    assert out.returncode == 3, out.stderr
    assert "R packages missing or at another version: dtw" in out.stderr
    assert "install_geolift_ref.sh" in out.stderr


def test_run_fails_when_r_is_not_the_pinned_reference(monkeypatch):
    """A drifted timing call, or another GeoLift, shows as R's live block
    shortlist leaving the committed gold, even when GEOX agrees with it."""
    ref_best = {f"{c}_{w}": case.gold_best(w).copy() for c in ("block", "iid") for w in (0, 1)}
    ref_best["block_0"].loc[3, "investment"] += 1.0
    monkeypatch.setattr(case, "_reference", lambda: {
        "time": {a: 10.0 for a in ARMS}, "runs": {a: [10.0] for a in ARMS},
        "best": ref_best, "session": {}})
    monkeypatch.setattr(case, "_ours", lambda: {
        "time": {a: 2.0 for a in ARMS}, "cold": 3.0,
        "best": {a: t.copy() for a, t in ref_best.items()}})
    out = case.run()
    ok, report = compare(out, case.EXPECTED)
    assert not ok and "FAIL  block_rows_reference_equal_gold" in report
    assert "PASS  block_rows_ours_equal_reference" in report


def test_blank_lines_are_ignored():
    spaced = R_OUTPUT.replace("\n", "\n\n")
    assert case.parse_timing(spaced)["time"] == case.parse_timing(R_OUTPUT)["time"]


def test_ours_runs_without_numba(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "numba", None)     # import numba raises
    monkeypatch.setattr(case, "_fit", lambda df, arm: case.gold_best(1))
    out = case._ours()
    assert set(out["time"]) == set(ARMS)


def test_the_comparison_reports_every_arm_and_the_first_call(monkeypatch):
    monkeypatch.setattr(case, "_reference", lambda: case.parse_timing(R_OUTPUT))
    monkeypatch.setattr(case, "_ours", lambda: {
        "time": {a: 0.5 for a in ARMS}, "cold": 3.25, "best": {}})
    out = case.comparison()
    rows = {r["quantity"]: (r["mlsynth"], r["reference"]) for r in out["rows"]}
    assert rows["block_0: seconds, fastest of 3"] == (0.5, 18.742)
    assert rows["iid_1: seconds, fastest of 3"] == (0.5, 13.347)
    assert rows["block_0: first fit, numba compilation included (s)"] == (3.25, 18.742)
    assert "augsynth 0.2.0" in out["reference"]["version"]
    assert out["mlsynth_call"]["config"]["augment"] is None
