"""Does a stratification's cut of the near-optimal groups predict its final cost? (phase 4b, affinity strata follow-up)

Every design of cost at most z(1 + g) uses only groups whose reduced cost at the root duals is at most z(1 + g) - L
(the reading in ``exact_split.py``). A stratification can use such a group only when all its markets share a stratum,
so the share of those groups it splits is what the partition gives up before any re-solve. This script rebuilds each
builder's strata of ``strata_affinity.py`` (deterministic: seed 0), measures that share at g = 0, 1% and 5%, and joins
it to the final cost and re-solve time that ``strata_affinity_results/`` recorded for the same panel, cap and builder.
No stratum is solved again; z is the recorded optimum.

Run (from the repository root): python -I -c '<path setup>; import survivor_cut as m; m.main(argv)' OUT.jsonl
RESULTS...  and  ... --summary OUT.jsonl.
"""
import json
import sys

import numpy as np

GAPS = (0.0, 0.01, 0.05)


def split_share(members, keep, lab):
    """Share of the groups ``members[keep]`` (rows padded with -1) whose markets lie in more than one stratum."""
    lab = np.asarray(lab)
    keep = np.asarray(keep, dtype=int)
    if keep.size == 0:
        return 0.0
    rows = np.asarray(members)[keep]
    if rows.max() >= lab.size:
        raise ValueError("a group holds a market with no stratum")
    split = [len(set(lab[r[r >= 0]].tolist())) > 1 for r in rows]
    return float(np.mean(split))


def run(spec, recorded, log):
    import strata_affinity as sa
    import strata_lp
    from mlsynth.utils.pangeo_helpers import columns, strata
    YD, _ = sa.make(spec)
    n = YD.shape[0]
    pool = columns.score_columns(np.arange(n), YD, sa.Q)
    k = columns.min_groups(n, sa.Q, 1)
    root = columns.root_lp(pool, k)
    x, rows = strata_lp.lp_weights(pool, root, k)
    A = strata.affinity(pool.members[rows], x, n)
    z, L = recorded[(spec, None)]["z"], float(root.bound)
    rc = np.asarray(root.reduced_costs)
    keeps = {g: np.flatnonzero(rc <= z * (1.0 + g) - L + 1e-9 * abs(z)) for g in GAPS}
    X = strata.cost_rows(YD, "ss_res")
    for cap in sa.CAPS:
        sizes = strata.split_sizes(n, cap)
        builders = {
            "kmeans": lambda: np.asarray(strata.balanced_kmeans(X, sizes, seed=0)[0]),
            "kmeans_kl": lambda: strata.kl_partition(A, np.asarray(strata.balanced_kmeans(X, sizes, seed=0)[0]), sizes),
            "average": lambda: sa.capped_average(A, cap),
            "line": lambda: sa.line_strata(A, cap),
        }
        for name, build in builders.items():
            lab = sa._relabel(build())
            old = recorded[(spec, cap, name)]
            kept = sa.kept_share(A, lab)
            rec = dict(panel=spec, cap=cap, method=name, kept=kept, kept_recorded=old["kept"],
                       final_over_z=old["final_over_z"], start_over_z=old["start_over_z"],
                       solve_seconds=old["solve_seconds"], opt_whole=old["opt_whole"])
            for g, keep in keeps.items():
                rec[f"survivors_{g:g}"] = int(keep.size)
                rec[f"split_{g:g}"] = split_share(pool.members, keep, lab)
            log(**rec)


def _recorded(paths):
    out = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            out[(r["panel"], r["cap"], r["method"]) if r["kind"] == "strata" else (r["panel"], None)] = r
    return out


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def summarize(path):
    recs = [json.loads(line) for line in open(path) if line.strip()]
    print(f"{len(recs)} runs; strata rebuilt identically: {all(abs(r['kept'] - r['kept_recorded']) < 1e-9 for r in recs)}")
    print()
    print("| gap | survivors (median) | split share: average / kmeans / kmeans_kl / line | rank corr. with final / z | "
          "within panel and cap | with re-solve seconds |")
    print("|---|---|---|---|---|---|")
    for g in GAPS:
        key = f"split_{g:g}"
        by = {m: np.mean([r[key] for r in recs if r["method"] == m]) for m in ("average", "kmeans", "kmeans_kl", "line")}
        s = np.array([r[key] for r in recs])
        f = np.log([r["final_over_z"] for r in recs])
        t = np.log([r["solve_seconds"] for r in recs])
        # Within a panel and cap the four builders face the same z and survivors, so the panel's difficulty drops out.
        within = []
        for pc in {(r["panel"], r["cap"]) for r in recs}:
            sub = [r for r in recs if (r["panel"], r["cap"]) == pc]
            if len({r[key] for r in sub}) > 1 and len({r["final_over_z"] for r in sub}) > 1:
                within.append(_spearman([r[key] for r in sub], [r["final_over_z"] for r in sub]))
        print(f"| {g:.0%} | {int(np.median([r[f'survivors_{g:g}'] for r in recs])):,} | "
              + " / ".join(f"{by[m]:.3f}" for m in by)
              + f" | {_spearman(s, f):+.2f} | {np.mean(within):+.2f} (mean of {len(within)}) | {_spearman(s, t):+.2f} |")
    o = np.array([r["opt_whole"] for r in recs])
    print()
    print(f"optimum groups whole: rank corr. with final / z {_spearman(o, np.log([r['final_over_z'] for r in recs])):+.2f}")


def main(argv):
    if argv and argv[0] == "--summary":
        summarize(argv[1])
        return
    out, paths = argv[0], argv[1:]
    recorded = _recorded(paths)
    done = set()
    try:
        done = {json.loads(line)["panel"] for line in open(out)}
    except FileNotFoundError:
        pass
    fh = open(out, "a", buffering=1)

    def log(**kw):
        fh.write(json.dumps(kw) + "\n")

    for spec in sorted({key[0] for key in recorded if key[1] is None} - done):
        run(spec, recorded, log)
        sys.stderr.write(f"{spec}\n")
        sys.stderr.flush()


if __name__ == "__main__":  # pragma: no cover - entry point
    main(sys.argv[1:])
