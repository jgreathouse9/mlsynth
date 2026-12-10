"""Neighbourhood re-solves gathered by near-optimal groups, against the centroid neighbourhoods (phase 4b follow-up).

``survivor_cut.py`` found that every stratification splits 90 to 96% of the groups that can appear in a design near
z, and that the re-solves decide the final cost. The library's re-solve (``strata.resolve_neighbourhoods``) gathers,
for each group of the design, the groups whose centroids lie nearest. Here a neighbourhood grows instead by the
groups that share the most near-optimal groups with the markets already taken. A group can enter a design cheaper
than the incumbent U only if its reduced cost is at most U - L (the reading in ``exact_split.py``), so the weights
need the incumbent and the root LP, not z: W_uv sums (U - L - rc_g) / (U - L) over those groups g holding u and v.

The study runs both re-solves from the same start (each builder's strata designed exactly, then the library's
passes over pairs of strata) at the same market limit and sweep cap, and records the final cost over z, the number
of exact solves and the seconds.

Run (from the repository root): python -I -c '<path setup>; import resolve_survivor as m; m.main(argv)' OUT.jsonl
PANEL...  and  ... --summary OUT.jsonl.
"""
import json
import math
import sys
import time

import numpy as np


def _total(groups):
    return math.fsum(float(g["score"]) for g in groups)


def survivor_weights(members, rc, slack, n):
    """W_uv = sum over groups g with rc_g <= slack of (slack - rc_g) / slack, over the pairs of g's markets."""
    from mlsynth.utils.pangeo_helpers import strata
    rc = np.asarray(rc, dtype=float)
    keep = np.flatnonzero(rc <= slack)
    w = np.clip((slack - rc[keep]) / slack, 0.0, None) if slack > 0 else np.ones(keep.size)
    return strata.affinity(np.asarray(members)[keep], w, n)


def neighbourhood(groups, W, i, limit):
    """Group i, then, while the markets number at most ``limit``, the group with the most weight W to the markets
    taken so far (ties in the groups' order); groups with no weight to them are not taken."""
    take = [i]
    taken = list(groups[i]["members"])
    size = len(taken)
    left = [j for j in range(len(groups)) if j != i]
    while left:
        score = [W[np.ix_(groups[j]["members"], taken)].sum() for j in left]
        b = int(np.argmax(score))
        k = len(groups[left[b]]["members"])
        if score[b] <= 0 or size + k > limit:
            break
        j = left.pop(b)
        take.append(j)
        taken += list(groups[j]["members"])
        size += k
    return take


def resolve(groups, W, solve, limit, *, min_groups=0, max_sweeps=10):
    """Sweeps of exact re-solves over :func:`neighbourhood`, accepted as the library's are: ``(groups, record)``."""
    groups = list(groups)
    W = np.asarray(W, dtype=float)
    if max(u for g in groups for u in g["members"]) >= W.shape[0]:
        raise ValueError("The weights must cover every market of the design.")
    start = _total(groups)
    sweeps = moves = solves = 0
    while sweeps < max_sweeps:
        sweeps += 1
        moved = False
        i = 0
        while i < len(groups):
            take = neighbourhood(groups, W, i, limit)
            if len(take) > 1:
                units = [int(u) for j in take for u in groups[j]["members"]]
                old = _total([groups[j] for j in take])
                new = solve(units)
                solves += 1
                if _total(new) < old - 1e-12 * max(1.0, abs(old)) and len(groups) - len(take) + len(new) >= min_groups:
                    drop = set(take)
                    groups = [g for j, g in enumerate(groups) if j not in drop] + list(new)
                    moves += 1
                    moved = True
            i += 1
        if not moved:
            break
    return groups, {"cost_start": start, "cost": _total(groups), "sweeps": sweeps, "moves": moves, "solves": solves}


# ---- the study -------------------------------------------------------------------------------------------------

RUNS = ((16, "kmeans_kl"), (24, "kmeans_kl"), (16, "kmeans"))


def run(spec, z, log):
    import strata_affinity as sa
    import strata_lp
    from mlsynth.utils.pangeo_helpers import columns, pipeline, strata
    YD, _ = sa.make(spec)
    n = YD.shape[0]
    Q = sa.Q
    pool = columns.score_columns(np.arange(n), YD, Q)
    k = columns.min_groups(n, Q, 1)
    root = columns.root_lp(pool, k)
    x, rows = strata_lp.lp_weights(pool, root, k)
    A = strata.affinity(pool.members[rows], x, n)
    L, rc = float(root.bound), np.asarray(root.reduced_costs)
    X = strata.cost_rows(YD, "ss_res")
    exact = lambda units: columns.solve_exact(np.asarray(sorted(units)), YD, Q)[0]
    for cap, method in RUNS:
        sizes = strata.split_sizes(n, cap)
        km = np.asarray(strata.balanced_kmeans(X, sizes, seed=0)[0])
        lab = sa._relabel(strata.kl_partition(A, km, sizes) if method == "kmeans_kl" else km)
        blocks = [[int(u) for u in np.flatnonzero(lab == j)] for j in range(int(lab.max()) + 1)]
        designs = [exact(b) for b in blocks]
        blocks, designs, _ = strata.resolve_pairs(
            blocks, designs, exact, fits=lambda m: columns.count_columns(m, Q) <= columns.MAX_COLUMNS, min_groups=1)
        start = [g for d in designs for g in d]
        U = _total(start)
        limit = min(pipeline.NEIGHBOURHOOD, 2 * cap)
        counted = {"n": 0}

        def counting(units):
            counted["n"] += 1
            return exact(units)

        t = time.perf_counter()
        _, rc_rec = strata.resolve_neighbourhoods(start, X, counting, limit, min_groups=1)
        t_c = time.perf_counter() - t
        t = time.perf_counter()
        W = survivor_weights(pool.members, rc, U - L, n)
        t_w = time.perf_counter() - t
        t = time.perf_counter()
        _, rs_rec = resolve(start, W, exact, limit, min_groups=1)
        t_s = time.perf_counter() - t
        log(panel=spec, cap=cap, method=method, z=z, start_over_z=U / z,
            centroid_over_z=rc_rec["cost"] / z, centroid_solves=counted["n"], centroid_seconds=t_c,
            centroid_sweeps=rc_rec["sweeps"],
            survivor_over_z=rs_rec["cost"] / z, survivor_solves=rs_rec["solves"], survivor_seconds=t_s + t_w,
            survivor_sweeps=rs_rec["sweeps"], weight_seconds=t_w, survivors=int((rc <= U - L).sum()))


def summarize(path):
    recs = [json.loads(line) for line in open(path) if line.strip()]
    gm = lambda v: math.exp(sum(math.log(a) for a in v) / len(v))
    print(f"{len(recs)} runs")
    print()
    print("| kind | cap | builder | start / z | centroid / z | survivor / z | survivor lower | centroid solves | "
          "survivor solves | centroid s | survivor s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    keys = sorted({(r["panel"].split(":")[0], r["cap"], r["method"]) for r in recs})
    for kind, cap, method in keys + [("all", None, None)]:
        rs_ = [r for r in recs if kind == "all" or (r["panel"].split(":")[0], r["cap"], r["method"]) == (kind, cap, method)]
        lower = sum(r["survivor_over_z"] < r["centroid_over_z"] - 1e-9 for r in rs_)
        higher = sum(r["survivor_over_z"] > r["centroid_over_z"] + 1e-9 for r in rs_)
        print(f"| {kind} | {cap or ''} | {method or ''} | {gm([r['start_over_z'] for r in rs_]):.4f} | "
              f"{gm([r['centroid_over_z'] for r in rs_]):.4f} | {gm([r['survivor_over_z'] for r in rs_]):.4f} | "
              f"{lower} of {len(rs_)} ({higher} higher) | {np.mean([r['centroid_solves'] for r in rs_]):.0f} | "
              f"{np.mean([r['survivor_solves'] for r in rs_]):.0f} | {np.mean([r['centroid_seconds'] for r in rs_]):.1f} | "
              f"{np.mean([r['survivor_seconds'] for r in rs_]):.1f} |")


def main(argv):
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
    fh = open(out, "a", buffering=1)

    def log(**kw):
        fh.write(json.dumps(kw) + "\n")

    for spec in specs:
        run(spec, zs[spec], log)
        sys.stderr.write(f"{spec}\n")
        sys.stderr.flush()


if __name__ == "__main__":  # pragma: no cover - entry point
    main(sys.argv[1:])
