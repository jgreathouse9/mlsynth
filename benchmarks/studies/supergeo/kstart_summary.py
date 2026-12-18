"""The balanced-clustering start study's summary: per cell and arm, the paired ratios against B, their medians and
95% bootstrap intervals, and the verdicts kstart_results/DOD.md fixes.

python -I kstart_summary.py <runs.jsonl> [<runs.jsonl> ...]"""
import collections
import json
import math
import sys

import numpy as np

SHARES = (0.05, 0.02, 0.01, 0.0)
PRIMARY = 0.01
ARMS = ("K", "L", "G", "O", "B2")
BOOT, BOOT_SEED = 4000, 0
REL = 1e-9


def _curve(rec):
    from benchmarks.studies.supergeo import kstart as ks
    return ks.incumbent_curve([tuple(e) for e in rec.get("events", [])])


def load(paths):
    """{(gen, n, Q, seed): {arm: record}} from the run files; a later record of an arm replaces an earlier one."""
    out = collections.defaultdict(dict)
    for p in paths:
        with open(p) as fh:
            for line in fh:
                if line.startswith("{"):
                    r = json.loads(line)
                    out[(r["gen"], r["n"], r["Q"], r["seed"])][r["arm"]] = r
    return dict(out)


def check(panel):
    """'ok' when B and every arm proved one optimum; 'short' when one stopped short of a proof or failed;
    'defect' when two proofs disagree (the study stops, DOD.md)."""
    recs = [r for r in panel.values()]
    if "B" not in panel or any("error" in r or r.get("status") != "optimal" for r in recs):
        return "short"
    z = [float(r["objective_value"]) for r in recs]
    zs = min(z)
    if any(abs(v - zs) > REL * max(abs(zs), 1e-300) + 1e-12 for v in z):
        return "defect"
    return "ok"


def metrics(panel):
    """Per arm: the paired ratios against B (t at each share, the primal integral over [0, T_B], T, nodes) and
    the start's cost over the optimum. Only for a panel whose check is 'ok'."""
    from benchmarks.studies.supergeo import kstart as ks
    b = panel["B"]
    zs = min(float(r["objective_value"]) for r in panel.values())
    TB = float(b["seconds"])
    cb = _curve(b)
    base = {e: ks.time_to(cb, zs, e) for e in SHARES}
    pib = ks.primal_integral(cb, zs, TB)
    out = {}
    for a, r in panel.items():
        if a == "B":
            continue
        c = _curve(r)
        m = {f"t{e}": ks.time_to(c, zs, e) / base[e] for e in SHARES}
        m["pi"] = ks.primal_integral(c, zs, TB) / pib
        m["T"] = float(r["seconds"]) / TB
        m["T_shared"] = (float(r["seconds"]) + float(r.get("shared_seconds", 0.0))) / TB
        m["nodes"] = (float(r.get("search_nodes") or 0) + 1.0) / (float(b.get("search_nodes") or 0) + 1.0)
        su = r.get("start_upper")
        m["start_over_opt"] = float(su) / zs if su is not None and zs > 0 else None
        m["beats_b_at_proof"] = (su is not None and b.get("proof_from_cost") is not None
                                 and float(su) < float(b["proof_from_cost"]) * (1 - REL))
        m["build"] = float(r.get("build_seconds", 0.0))
        out[a] = m
    return out


def median_ci(ratios, boot=BOOT, seed=BOOT_SEED):
    """(median, low, high): the median of paired ratios and a 95% percentile-bootstrap interval of it, on the log
    scale (a ratio of 0.5 and one of 2 are equally far from 1)."""
    x = np.log(np.asarray(ratios, dtype=float))
    if x.size == 0:
        return (math.nan,) * 3
    rng = np.random.default_rng(seed)
    meds = np.median(x[rng.integers(0, x.size, size=(boot, x.size))], axis=1)
    lo, hi = np.quantile(meds, [0.025, 0.975])
    return float(np.exp(np.median(x))), float(np.exp(lo)), float(np.exp(hi))


def passes(stat, bar=0.90):
    """A ratio passes when its median is at most ``bar`` and its interval lies below 1."""
    med, _, hi = stat
    return med <= bar and hi < 1.0


def slower(stat):
    """An interval wholly above 1."""
    return stat[1] > 1.0


def summarize(panels):
    """{(n, Q): {"panels", "short", "defect", "stages", arm: {metric: (median, low, high) or share}}}."""
    cells = collections.defaultdict(lambda: dict(ok=[], short=0, defect=0))
    for (gen, n, Q, seed), p in panels.items():
        state = check(p)
        cell = cells[(n, Q)]
        if state == "ok":
            cell["ok"].append((p, metrics(p)))
        else:
            cell[state] += 1
    out = {}
    for key, cell in sorted(cells.items()):
        res = dict(panels=len(cell["ok"]), short=cell["short"], defect=cell["defect"])
        st = [p["B"]["stages"] for p, _ in cell["ok"]]
        res["stages"] = {k: float(np.median([s[k] for s in st])) for k in ("before_proof", "proof", "after_proof")} \
            if st else {}
        for a in ARMS:
            ms = [m[a] for _, m in cell["ok"] if a in m]
            if not ms:
                continue
            r = {k: median_ci([m[k] for m in ms]) for k in [f"t{e}" for e in SHARES] + ["pi", "T", "T_shared",
                                                                                       "nodes"]}
            r["faster_t1"] = float(np.mean([m[f"t{PRIMARY}"] < 1.0 for m in ms]))
            r["faster_T"] = float(np.mean([m["T"] < 1.0 for m in ms]))
            so = [m["start_over_opt"] for m in ms if m["start_over_opt"] is not None]
            r["start_over_opt"] = float(np.median(so)) if so else None
            r["beats_b_at_proof"] = int(sum(m["beats_b_at_proof"] for m in ms))
            r["build"] = float(np.median([m["build"] for m in ms]))
            res[a] = r
        out[key] = res
    return out


def start_stage_leads(cell):
    s = cell.get("stages") or {}
    return bool(s) and s["before_proof"] > s["proof"] + s["after_proof"]


def verdicts(summary):
    """Per arm K, L, G: 'smoke fail', 'smoke pass, no ship' or 'ship (warm)', by DOD.md's rules; and whether
    stage 1 stops."""
    qualify = [k for k, c in summary.items() if start_stage_leads(c)]
    if not qualify:
        qualify = [k for k, c in summary.items() if "O" in c and c["O"]["T"][0] <= 0.90]
    out = {}
    for a in ("K", "L", "G"):
        cells = {k: c[a] for k, c in summary.items() if a in c}
        if not any(passes(r[f"t{PRIMARY}"]) for r in cells.values()):
            out[a] = "smoke fail"
        elif qualify and all(k in cells and passes(cells[k]["T"]) for k in qualify) \
                and not any(slower(r["T"]) for r in cells.values()):
            out[a] = "ship (warm)"
        else:
            out[a] = "smoke pass, no ship"
    beat = sum(c[a]["beats_b_at_proof"] for c in summary.values() for a in ("K", "L", "G") if a in c)
    oracle_small = all(c["O"]["T"][0] > 0.90 for c in summary.values() if "O" in c)
    return out, dict(stop=(beat == 0 and oracle_small), starts_beating_b=beat, oracle_under_10pct=oracle_small,
                     ship_cells=qualify)


def _f(stat):
    return "n/a" if stat is None else f"{stat[0]:.3f} ({stat[1]:.3f}-{stat[2]:.3f})"


def report(summary):
    lines = []
    for (n, Q), c in summary.items():
        s = c.get("stages") or {}
        lines.append(f"\n### n = {n}, Q = {Q}: {c['panels']} panels proved by every arm, {c['short']} short, "
                     f"{c['defect']} disagreeing")
        if s:
            lines.append(f"B's median stages: before the proof {s['before_proof']:.3f} s, proof {s['proof']:.3f} s, "
                         f"after {s['after_proof']:.3f} s")
        lines.append("\n| arm | start / z* | build s | beats B's proof start | t_5% | t_1% | t_0 | primal integral | "
                     "T | T with shared | nodes | faster t_1% | faster T |")
        lines.append("| --- " * 13 + "|")
        for a in ARMS:
            if a not in c:
                continue
            r = c[a]
            so = "n/a" if r["start_over_opt"] is None else f"{r['start_over_opt']:.3f}"
            lines.append(f"| {a} | {so} | {r['build']:.3f} | {r['beats_b_at_proof']} | {_f(r['t0.05'])} | "
                         f"{_f(r['t0.01'])} | {_f(r['t0.0'])} | {_f(r['pi'])} | {_f(r['T'])} | {_f(r['T_shared'])} | "
                         f"{_f(r['nodes'])} | {r['faster_t1']:.2f} | {r['faster_T']:.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":   # pragma: no cover - the report's command line; report() and verdicts() are tested
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    s = summarize(load(sys.argv[1:]))
    print(report(s))
    v, stop = verdicts(s)
    print("\nverdicts:", v)
    print("stage-1 stop:", stop)
