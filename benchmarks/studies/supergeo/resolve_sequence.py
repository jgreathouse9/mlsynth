"""Re-solves in sequence: the centroid re-solve, then the survivor re-solve, and the reverse.

The survivor study (``resolve_survivor.py``) ran the library's centroid re-solve and the survivor re-solve
from the same start, each alone. Neither reached the other's design on most panels: the survivor
re-solve ended lower on 22 of 60 runs and higher on 13. If the two gather different neighbourhoods,
running one from the other's end can reach a design neither finds alone. This study measures that,
on the same 20 panels and the same three stratifications, with four arms from one start:

    centroid alone, survivor alone, centroid then survivor, survivor then centroid.

The second re-solve in a sequence takes its survivors at the slack its own start leaves, U - L with
U the cost the first re-solve reached, so it gathers by fewer and nearer groups than a survivor
re-solve run from the strata's start.

Run with ``python -I`` from a launcher that puts the repository root and this directory on the path.
"""
import json
import math
import sys
import time

import numpy as np

try:
    from benchmarks.studies.supergeo import resolve_survivor as rs
except ImportError:  # pragma: no cover - the study's launcher puts this directory on the path
    import resolve_survivor as rs


def _markets(groups):
    return sorted(int(u) for g in groups for u in g["members"])


def chain(groups, steps):
    """Apply each re-solve in turn, each from the design the previous one ended at.

    A step takes a list of groups and returns ``(groups, record)``. Every step must keep the markets
    and must not raise the design's cost; a step that does either is a defect in the step, and the
    chain raises ValueError naming it. Returns the last design and the records in order.
    """
    recs = []
    markets = _markets(groups)
    for step in steps:
        before = sum(float(g["score"]) for g in groups)
        out, rec = step(groups)
        if _markets(out) != markets:
            raise ValueError("a re-solve step changed the markets covered")
        after = sum(float(g["score"]) for g in out)
        if after > before + 1e-9 * max(1.0, abs(before)):
            raise ValueError(f"a re-solve step raised the cost from {before} to {after}")
        groups = out
        recs.append(rec)
    return groups, recs


def run(spec, z, log):  # pragma: no cover - the study run itself, measured by its log
    import strata_affinity as sa
    import strata_lp
    from mlsynth.utils.pangeo_helpers import columns, pipeline, strata
    YD, _ = sa.make(spec)
    n = YD.shape[0]
    Q = sa.Q
    pool = columns.score_columns(np.arange(n), YD, Q)
    k = columns.min_groups(n, Q, 1)
    root = columns.root_lp(pool, k)
    L, rc = float(root.bound), np.asarray(root.reduced_costs)
    X = strata.cost_rows(YD, "ss_res")
    x, rows = strata_lp.lp_weights(pool, root, k)
    A = strata.affinity(pool.members[rows], x, n)
    exact = lambda units: columns.solve_exact(np.asarray(sorted(units)), YD, Q)[0]
    total = lambda gs: sum(float(g["score"]) for g in gs)
    for cap, method in rs.RUNS:
        sizes = strata.split_sizes(n, cap)
        km = np.asarray(strata.balanced_kmeans(X, sizes, seed=0)[0])
        lab = sa._relabel(strata.kl_partition(A, km, sizes) if method == "kmeans_kl" else km)
        blocks = [[int(u) for u in np.flatnonzero(lab == j)] for j in range(int(lab.max()) + 1)]
        designs = [exact(b) for b in blocks]
        blocks, designs, _ = strata.resolve_pairs(
            blocks, designs, exact, fits=lambda m: columns.count_columns(m, Q) <= columns.MAX_COLUMNS, min_groups=1)
        start = [g for d in designs for g in d]
        limit = min(pipeline.NEIGHBOURHOOD, 2 * cap)

        def centroid(groups):
            counted = {"n": 0}

            def counting(units):
                counted["n"] += 1
                return exact(units)
            t = time.perf_counter()
            out, rec = strata.resolve_neighbourhoods(groups, X, counting, limit, min_groups=1)
            return out, {"cost": rec["cost"], "solves": counted["n"], "seconds": time.perf_counter() - t}

        def survivor(groups):
            t = time.perf_counter()
            W = rs.survivor_weights(pool.members, rc, total(groups) - L, n)
            out, rec = rs.resolve(groups, W, exact, limit, min_groups=1)
            return out, {"cost": rec["cost"], "solves": rec["solves"], "seconds": time.perf_counter() - t}

        arms = {"c": [centroid], "s": [survivor], "cs": [centroid, survivor], "sc": [survivor, centroid]}
        row = {"panel": spec, "cap": cap, "method": method, "z": z, "start_over_z": total(start) / z}
        for name, steps in arms.items():
            _, recs = chain(start, steps)
            row[f"{name}_over_z"] = recs[-1]["cost"] / z
            row[f"{name}_solves"] = sum(r["solves"] for r in recs)
            row[f"{name}_seconds"] = sum(r["seconds"] for r in recs)
            row[f"{name}_steps_over_z"] = [r["cost"] / z for r in recs]
        log(**row)


ARMS = ("c", "s", "cs", "sc")


def summarize(path):  # pragma: no cover - prints the study's table
    recs = [json.loads(line) for line in open(path) if line.strip()]
    gm = lambda v: math.exp(sum(math.log(a) for a in v) / len(v))
    print(f"{len(recs)} runs")
    print()
    print("| kind | start / z | " + " | ".join(f"{a} / z" for a in ARMS) + " | best of c, s | at z (" +
          ", ".join(ARMS) + ") | " + " | ".join(f"{a} solves" for a in ARMS) + " | " +
          " | ".join(f"{a} s" for a in ARMS) + " |")
    print("|---" * (3 + 3 * len(ARMS) + 1) + "|")
    kinds = sorted({r["panel"].split(":")[0] for r in recs})
    for kind in kinds + ["all"]:
        rs_ = [r for r in recs if kind == "all" or r["panel"].split(":")[0] == kind]
        at_z = ", ".join(str(sum(r[f"{a}_over_z"] < 1 + 1e-9 for r in rs_)) for a in ARMS)
        print(f"| {kind} | {gm([r['start_over_z'] for r in rs_]):.4f} | " +
              " | ".join(f"{gm([r[f'{a}_over_z'] for r in rs_]):.4f}" for a in ARMS) +
              f" | {gm([min(r['c_over_z'], r['s_over_z']) for r in rs_]):.4f} | {at_z} | " +
              " | ".join(f"{np.mean([r[f'{a}_solves'] for r in rs_]):.0f}" for a in ARMS) + " | " +
              " | ".join(f"{np.mean([r[f'{a}_seconds'] for r in rs_]):.1f}" for a in ARMS) + " |")
    print()
    for a, b in (("cs", "c"), ("cs", "s"), ("sc", "s"), ("sc", "c"), ("cs", "sc")):
        d = np.array([math.log(r[f"{a}_over_z"] / r[f"{b}_over_z"]) for r in recs])
        print(f"{a} vs {b}: lower {int((d < -1e-9).sum())}, higher {int((d > 1e-9).sum())}, "
              f"mean log ratio {d.mean():+.4f} (SE {d.std(ddof=1) / math.sqrt(len(d)):.4f})")


def main(argv):  # pragma: no cover - entry point
    if argv and argv[0] == "--summary":
        summarize(argv[1])
        return
    out, z_paths, specs = argv[0], [], []
    for a in argv[1:]:
        (z_paths if a.endswith(".jsonl") else specs).append(a)
    zs = {}
    for p in z_paths:
        for line in open(p):
            r = json.loads(line)
            if r["kind"] == "panel":
                zs[r["panel"]] = r["z"]
    import strata_affinity as sa
    sa._one_thread()
    fh = open(out, "a", buffering=1)

    def log(**kw):
        fh.write(json.dumps(kw) + "\n")

    for spec in specs:
        run(spec, zs[spec], log)
        sys.stderr.write(f"{spec}\n")
        sys.stderr.flush()


if __name__ == "__main__":  # pragma: no cover - entry point
    main(sys.argv[1:])
