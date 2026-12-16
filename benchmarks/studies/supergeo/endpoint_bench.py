"""The definition of done for PANGEO's exact-path speed work: the code as it began against the code at the end.

Two git refs (the baseline, ``BASELINE``: origin/main as of the start of Tuesday 2026-12-15 UTC, and an endpoint,
origin/main by default) each solve the same arms through the public estimator (``PANGEO(...).fit()``), in fresh
processes, one thread for every library, with ``verbose`` on so each solve writes its solver log. Per arm the
report says whether the two agree on the design and how long each took:

- ``same design``: both reach status ``optimal`` and choose the same set of supergeo pairs (each pair read as its
  two halves, unordered, so the treatment coin does not count);
- ``tie``: both optimal, different pairs, costs equal to a relative 1e-9 (two optimal designs);
- ``disagree``: anything else on an arm both prove (one cost lower, or one not optimal). A disagreement is a defect
  in one of the two refs until shown otherwise;
- on an arm neither proves inside its limits (``--limits``), the lower final cost and the proved gaps.

Seconds are the median of ``--repeats`` warm fits (each process first fits a 20-market arm at the same Q, so the
compiled kernels are cached and loaded), runs of the two refs interleaved so drift on the machine falls on both.
The machine's load average is recorded with every run; with ``--require-idle`` the run refuses to start while it
is above 1.0.

Usage::

    python -m benchmarks.studies.supergeo.endpoint_bench run --out DIR [--endpoint REF] [--tier 1|2|3]
    python -m benchmarks.studies.supergeo.endpoint_bench report --out DIR

Done, for the bound and proof work, means: ``same design`` or ``tie`` on every tier-1 and tier-2 arm, the endpoint
no slower than the baseline on any arm beyond the run-to-run spread of the baseline's own repeats, and the solver
logs of both kept beside the table (``DIR/logs``).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

#: origin/main at the start of Tuesday 2026-12-15 (UTC): #1344, the last merge before that day.
BASELINE = "7c2b2e501"

#: Tier 1: the bound-search bench (each solves in seconds). Tier 2: seasonal Q = 3 arms of 52-60 markets (one to
#: five minutes). Tier 3: arms past the stored path's column limit, solved to their limits, not proved.
TIERS = {
    1: ["seasonal:40:rw", "geolift:4", "geolift:6", "geolift:5", "geolift:15", "seasonal:60:ar1", "seasonal:60:rw",
        "seasonal:32:rw:3", "seasonal:36:rw:3", "geolift:4:3", "seasonal:40:rw:3", "seasonal:40:ar1:3",
        "seasonal:20:rw:4"],
    2: ["s52:3:0:rw", "s52:3:1:rw", "s52:3:2:rw", "s52:3:0:ar1", "s56:3:0:rw", "s60:3:0:rw"],
    3: ["s160:2:0:rw", "s211:2:0:rw"],
}

THREADS = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
                            "VECLIB_MAXIMUM_THREADS")}

TIE_RTOL = 1e-9


def panel(arm: str):
    """The arm's pre-period matrix and Q. Tier-1 names are the bound-search bench's (``bound_search._bench_panel``);
    ``s<n>:<Q>:<seed>:<factor>`` is a seasonal panel of n markets, all 60 periods, as the stage studies used."""
    import numpy as np
    if arm.startswith("s") and not arm.startswith("seasonal"):
        from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, prepare_pangeo_inputs
        n, Q, seed, factor = arm[1:].split(":")
        df = make_seasonal_sales_panel(units_per_arm=int(n), arms=("A",), T=60, seed=int(seed), factor=factor)
        inp = prepare_pangeo_inputs(df=df, outcome="sales", arm="arm", unitid="unit", time="time")
        return np.asarray(inp.Y, dtype=float)[np.asarray(inp.arm_units["A"])], int(Q)
    from benchmarks.studies.supergeo import bound_search as bs
    return bs._bench_panel(arm)


def write_panels(arms, out):
    """One parquet per arm: the long panel both refs fit (unit, time, arm, sales)."""
    import numpy as np
    import pandas as pd
    os.makedirs(os.path.join(out, "panels"), exist_ok=True)
    meta = {}
    for arm in arms:
        Y, Q = panel(arm)
        n, T = Y.shape
        df = pd.DataFrame({"unit": np.repeat([f"m{i:03d}" for i in range(n)], T), "time": np.tile(np.arange(T), n),
                           "arm": "A", "sales": Y.ravel()})
        df.to_parquet(os.path.join(out, "panels", _slug(arm) + ".parquet"))
        meta[arm] = {"n": n, "T": T, "Q": Q}
    return meta


def _slug(arm: str) -> str:
    return arm.replace(":", "_")


def worktree(ref: str, root: str) -> tuple[str, str]:
    """A detached worktree of ``ref`` under ``root``, and the full SHA it is at."""
    sha = subprocess.check_output(["git", "-C", REPO, "rev-parse", ref], text=True).strip()
    path = os.path.join(root, "tree_" + sha[:12])
    if not os.path.isdir(path):
        subprocess.check_call(["git", "-C", REPO, "worktree", "add", "--detach", "-q", path, sha])
    return path, sha


def compare(a: dict, b: dict) -> str:
    """The verdict on one arm from two runs' results (``runner`` output): see the module docstring."""
    if a.get("error") or b.get("error"):
        return "error"
    oa, ob = a["status"] == "optimal", b["status"] == "optimal"
    if oa and ob:
        if a["pairs"] == b["pairs"]:
            return "same design"
        if abs(a["cost"] - b["cost"]) <= TIE_RTOL * max(abs(a["cost"]), abs(b["cost"]), 1e-300):
            return "tie"
        return "disagree"
    if oa != ob:
        # one proves, the other does not: agreement only if the unproved one found no cheaper design
        proved, other = (a, b) if oa else (b, a)
        if other["cost"] < proved["cost"] * (1 - TIE_RTOL):
            return "disagree"
        return ("baseline" if oa else "endpoint") + " proves only"
    return "neither proves"


RUNNER = r'''
import json, logging, os, sys, time, warnings
tree, panel_path, Q, log_path, limits = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], json.loads(sys.argv[5])
sys.path.insert(0, tree)
import numpy as np, pandas as pd
import mlsynth
assert os.path.realpath(mlsynth.__file__).startswith(os.path.realpath(tree)), mlsynth.__file__
from mlsynth import PANGEO
from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel
def fit(df, verbose):
    cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time",
           "max_supergeo_size": Q, "verbose": verbose}
    cfg.update(limits)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO(cfg).fit()
warm = make_seasonal_sales_panel(units_per_arm=20, arms=("A",), T=42, seed=1)
t = time.perf_counter(); fit(warm, False); warm_s = time.perf_counter() - t
handler = logging.FileHandler(log_path, mode="w")
handler.setFormatter(logging.Formatter("%(relativeCreated)10.0f ms %(name)s %(message)s"))
logging.getLogger("mlsynth").addHandler(handler)
logging.getLogger("mlsynth").setLevel(logging.INFO)
df = pd.read_parquet(panel_path)
t = time.perf_counter(); res = fit(df, True); s = time.perf_counter() - t
d = res.arm_designs["A"]
rep = res.mip_reports.get("A")
pairs = sorted(sorted([sorted(map(str, p.treatment)), sorted(map(str, p.control))]) for p in d.pairs)
out = {"seconds": s, "warm_seconds": warm_s, "cost": float(d.total_gap_variance), "pairs": pairs,
       "status": rep.status if rep else "", "proven_gap": rep.proven_gap if rep else None,
       "dual_bound": rep.dual_bound if rep else None, "lagrangian_bound": rep.lagrangian_bound if rep else None,
       "search": rep.search if rep else None, "search_nodes": rep.search_nodes if rep else None,
       "search_work": rep.search_work if rep else None, "node_count": rep.node_count if rep else None,
       "columns_scored": rep.columns_scored if rep else None}
print("RESULT " + json.dumps(out))
'''


def run_one(tree, panel_path, Q, log_path, limits, env, timeout):
    t = time.time()
    load = os.getloadavg()[0]
    try:
        p = subprocess.run([sys.executable, "-c", RUNNER, tree, panel_path, str(Q), log_path, json.dumps(limits)],
                           capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"timeout {timeout}s", "load": load, "started": t}
    line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    if p.returncode or not line:
        return {"error": (p.stderr or p.stdout)[-2000:], "load": load, "started": t}
    r = json.loads(line[-1][7:])
    r.update(load=load, started=t)
    return r


def cmd_run(args):
    out = os.path.abspath(args.out)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    arms = [a for t in range(1, args.tier + 1) for a in TIERS[t]] if not args.arms else args.arms.split(",")
    if args.require_idle and os.getloadavg()[0] > 1.0:
        raise SystemExit(f"load average {os.getloadavg()[0]:.2f} > 1.0: the timings would be noise")
    meta = write_panels(arms, out)
    root = os.path.join(out, "trees")
    os.makedirs(root, exist_ok=True)
    refs = {"baseline": worktree(args.baseline, root), "endpoint": worktree(args.endpoint, root)}
    env = dict(os.environ, **THREADS)
    limits = json.loads(args.limits)
    path = os.path.join(out, "runs.jsonl")
    with open(path, "a", buffering=1) as fh:
        fh.write(json.dumps({"meta": meta, "refs": {k: v[1] for k, v in refs.items()}, "limits": limits,
                             "python": sys.version.split()[0], "cpus": os.cpu_count()}) + "\n")
        for arm in arms:
            for rep in range(args.repeats):
                order = ("baseline", "endpoint") if rep % 2 == 0 else ("endpoint", "baseline")
                for side in order:
                    tree, sha = refs[side]
                    env_side = dict(env, NUMBA_CACHE_DIR=os.path.join(out, "numba_" + sha[:12]))
                    log = os.path.join(out, "logs", f"{_slug(arm)}.{side}.{rep}.log")
                    r = run_one(tree, os.path.join(out, "panels", _slug(arm) + ".parquet"), meta[arm]["Q"], log,
                                limits, env_side, args.timeout)
                    r.update(arm=arm, side=side, sha=sha, repeat=rep, log=log)
                    fh.write(json.dumps(r) + "\n")
                    print(f"{arm:20s} {side:8s} rep {rep}: "
                          + (f"{r['seconds']:8.2f} s {r['status']:14s} cost {r['cost']:.10g}"
                             if "seconds" in r else "ERROR " + r["error"][-200:]), flush=True)
    cmd_report(args)


def cmd_report(args):
    out = os.path.abspath(args.out)
    rows = [json.loads(x) for x in open(os.path.join(out, "runs.jsonl"))]
    head = [r for r in rows if "meta" in r][-1]
    runs = [r for r in rows if "arm" in r]
    arms = list(dict.fromkeys(r["arm"] for r in runs))
    lines = [f"baseline {head['refs']['baseline'][:9]}  endpoint {head['refs']['endpoint'][:9]}  "
             f"python {head['python']}  cpus {head['cpus']}  limits {head['limits']}", "",
             "| arm | verdict | baseline s | endpoint s | ratio | baseline spread | status (b / e) | cost (b / e) "
             "| proof nodes (b / e) | max load |", "|" + "---|" * 10]
    for arm in arms:
        a = [r for r in runs if r["arm"] == arm and r["side"] == "baseline"]
        b = [r for r in runs if r["arm"] == arm and r["side"] == "endpoint"]
        ok_a, ok_b = [r for r in a if "seconds" in r], [r for r in b if "seconds" in r]
        if not ok_a or not ok_b:
            lines.append(f"| {arm} | error | | | | | | | | |")
            continue
        verdicts = {compare(x, y) for x, y in zip(ok_a, ok_b)}
        sa, sb = statistics.median(r["seconds"] for r in ok_a), statistics.median(r["seconds"] for r in ok_b)
        spread = (max(r["seconds"] for r in ok_a) - min(r["seconds"] for r in ok_a)) / sa if sa else 0.0
        load = max(r["load"] for r in ok_a + ok_b)
        lines.append(f"| {arm} | {' / '.join(sorted(verdicts))} | {sa:.2f} | {sb:.2f} | {sb / sa:.3f} | "
                     f"{100 * spread:.1f}% | {ok_a[0]['status']} / {ok_b[0]['status']} | "
                     f"{ok_a[0]['cost']:.10g} / {ok_b[0]['cost']:.10g} | "
                     f"{ok_a[0]['search_nodes']} / {ok_b[0]['search_nodes']} | {load:.2f} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "REPORT.md"), "w") as fh:
        fh.write(text)
    print(text)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--baseline", default=BASELINE)
    r.add_argument("--endpoint", default="origin/main")
    r.add_argument("--tier", type=int, default=2, choices=(1, 2, 3))
    r.add_argument("--arms", default="", help="comma-separated arm names; overrides --tier")
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--timeout", type=float, default=3600.0)
    r.add_argument("--limits", default="{}", help="JSON of PANGEO config fields applied to both refs")
    r.add_argument("--require-idle", action="store_true")
    r.set_defaults(func=cmd_run)
    q = sub.add_parser("report")
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_report)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
