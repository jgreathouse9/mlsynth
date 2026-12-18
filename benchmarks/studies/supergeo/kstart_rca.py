"""Why the clustering starts of kstart.py never beat the library's incumbent at the start of its proof (the RCA in
kstart_results/RCA.md).

Instruments:
  kept_share  the share of a design's groups whose markets all lie in one stratum: a start built from strata can
              hold only those groups, so a design whose groups are cut is out of its reach;
  sim         the mean squared distance between markets of one group over the mean over all pairs of markets, on
              the cost's rows (``strata.cost_rows``): near 0 a design's groups are tight clusters, near 1 their
              markets are as far apart as markets drawn at random (the SIM of strata_planted.py);
  penalty     the cost of the best design whose groups stay inside the strata (each stratum solved exactly) over
              the optimum;
  cuts        the share of the pool's groups a start built from the strata can hold, and how much dearer each
              market's cheapest group becomes when it must stay inside its stratum.

python -I -u kstart_rca.py <root> panels <n> <Q> <gen:seed,...> <out.jsonl>
python -I -u kstart_rca.py <root> dial_s <n> <Q> <s,...> <seeds> <sigma> <out.jsonl>
python -I -u kstart_rca.py <root> dial_size <n> <Q> <gen> <seeds> <size,...> <out.jsonl>
python -I -u kstart_rca.py <root> cuts <n> <Q> <gen:seed,...> <out.jsonl>"""
import json
import os
import re
import sys

import numpy as np


def groups_of(chosen, idx):
    """A design's groups as arrays of positions in ``idx`` (0 .. n - 1)."""
    pos = {int(u): p for p, u in enumerate(idx)}
    return [np.array(sorted(pos[int(u)] for u in np.asarray(g["members"]).ravel())) for g in chosen]


def kept_share(groups, labels):
    """The share of groups whose markets all carry one label."""
    labels = np.asarray(labels)
    if not groups:
        return float("nan")
    return float(np.mean([np.unique(labels[g]).size == 1 for g in groups]))


def sim(groups, X):
    """Mean squared distance between two markets of one group, over the mean over all pairs of markets."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    sq = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    allp = sq[np.triu_indices(n, 1)].mean()
    within = [sq[a, b] for g in groups for i, a in enumerate(g) for b in g[i + 1:]]
    if not within or allp == 0:
        return float("nan")
    return float(np.mean(within) / allp)


def strata_cost(idx, Y, Q, labels):
    """(cost, statuses): the sum over strata of each stratum's exact optimum, and the solves' statuses."""
    from benchmarks.studies.supergeo import kstart as ks
    total, status = 0.0, []
    for j in np.unique(labels):
        _, d, _, _ = ks.solve(idx[labels == j], Y, Q, log=False)
        total += float(d["objective_value"])
        status.append(d["status"])
    return total, sorted(set(status))


def b_trace(idx, Y, Q):
    """B's solve: (design, optimum, the quick search's design cost, POPMUSIC's before and after, the proof's
    start cost), read from its log."""
    from benchmarks.studies.supergeo import kstart as ks
    ch, d, _, _ = ks.solve(idx, Y, Q)
    out = dict(z=float(d["objective_value"]), status=d["status"], quick=None, pm_from=None, pm_to=None,
               proof_from=None, source=d.get("search_start"))
    for _, msg in d["_lines"]:
        m = re.match(r"^quick search: [^,]+, [\d,]+ nodes over [\d,]+ groups, design (\S+), ", msg)
        if m:
            out["quick"] = float(m.group(1))
        m = re.match(r"^POPMUSIC on the proof's start: (\S+) -> (\S+), ", msg)
        if m:
            out["pm_from"], out["pm_to"] = float(m.group(1)), float(m.group(2))
        m = re.match(r"^proof from the \S+ design \((\S+)\): ", msg)
        if m:
            out["proof_from"] = float(m.group(1))
    return ch, out


def random_labels(sizes, rng):
    lab = np.concatenate([np.full(s, j) for j, s in enumerate(sizes)])
    return rng.permutation(lab)


def inside(members, labels):
    """Per pool row (members padded with -1): whether every market of the group carries one label, so that a start
    built from the strata can hold it."""
    members = np.asarray(members)
    lab = np.asarray(labels)[np.clip(members, 0, None)]
    lab = np.where(members >= 0, lab, -1)
    first = lab[:, :1]
    return np.all((lab == first) | (members < 0), axis=1)


def cheapest_ratio(members, cost, keep, n):
    """Per market: the cost of its cheapest group among the rows ``keep`` marks over the cost of its cheapest group
    among all rows (at least 1; 1 where the cheapest group is kept)."""
    members, cost, keep = np.asarray(members), np.asarray(cost, dtype=float), np.asarray(keep, dtype=bool)
    out = np.empty(n)
    for u in range(n):
        has = (members == u).any(axis=1)
        out[u] = cost[has & keep].min() / cost[has].min()
    return out


def cuts_record(gen, n, Q, seed, idx, Y, size=20):
    """What the k-means strata of ``size`` cut from the pool: the share of all groups that lie inside one stratum,
    the share of the optimum's groups that do, each market's cheapest group inside its stratum over its cheapest
    overall (median), and the optimum's groups' ranks among all groups by cost (median, largest)."""
    from mlsynth.utils.pangeo_helpers import columns, strata
    pool = columns.score_columns(idx, Y, Q)
    X = strata.cost_rows(Y[idx], "ss_res")
    lab, _ = strata.balanced_kmeans(X, strata.split_sizes(n, size), seed=0)
    keep = inside(pool.members, lab)
    ch, _ = b_trace(idx, Y, Q)
    rows = np.array([columns.column_index(tuple(int(p) for p in g), n) for g in groups_of(ch, idx)])
    rank = np.empty(pool.cost.size, dtype=np.int64)
    rank[np.argsort(pool.cost, kind="stable")] = np.arange(pool.cost.size)
    return dict(gen=gen, n=n, Q=Q, seed=seed, size=size, groups=int(pool.cost.size),
                share_inside=float(keep.mean()), optimum_inside=float(keep[rows].mean()),
                cheapest_ratio_median=float(np.median(cheapest_ratio(pool.members, pool.cost, keep, n))),
                optimum_rank_median=float(np.median(rank[rows])), optimum_rank_max=int(rank[rows].max()))


def panel_record(gen, n, Q, seed, idx, Y, size=20, draws=3):
    """Every instrument on one panel: B's trace, the optimum's group sizes, SIM (all groups, pairs, larger groups),
    and for K, L and random strata of ``size``: kept share and penalty."""
    from mlsynth.utils.pangeo_helpers import columns, strata
    ch, tr = b_trace(idx, Y, Q)
    z = tr["z"]
    X = strata.cost_rows(Y[idx], "ss_res")
    G = groups_of(ch, idx)
    sizes_opt = [int(g.size) for g in G]
    rec = dict(gen=gen, n=n, Q=Q, seed=seed, size=size, trace=tr, group_sizes=sizes_opt,
               sim_all=sim(G, X), sim_pairs=sim([g for g in G if g.size == 2], X),
               sim_large=sim([g for g in G if g.size > 2], X))
    sizes = strata.split_sizes(n, size)
    lab_k, _ = strata.balanced_kmeans(X, sizes, seed=0)
    pool = columns.score_columns(idx, Y, Q)
    root = columns.root_lp(pool, columns.min_groups(n, Q, 1))
    A = strata.affinity(root.primal_members, root.primal_x, n)
    lab_l = strata.kl_partition(A, lab_k, sizes)
    labs = dict(K=lab_k, L=lab_l)
    rng = np.random.default_rng(1000 + seed)
    for r in range(draws):
        labs[f"R{r}"] = random_labels(sizes, rng)
    for name, lab in labs.items():
        c, st = strata_cost(idx, Y, Q, lab)
        rec[name] = dict(kept=kept_share(G, lab), kept_pairs=kept_share([g for g in G if g.size == 2], lab),
                         kept_large=kept_share([g for g in G if g.size > 2], lab), penalty=c / z if z else None,
                         status=st)
    # the start's cost read back from the pool, independently of the strata solves' objective values (link 2a)
    chs = []
    for j in np.unique(lab_k):
        c_j, _, _, _ = __import__("benchmarks.studies.supergeo.kstart", fromlist=["solve"]).solve(
            idx[lab_k == j], Y, Q, log=False)
        chs += c_j
    rows = [columns.column_index(tuple(int(p) for p in g), n) for g in groups_of(chs, idx)]
    rec["K"]["pool_cost_over_z"] = float(sum(float(pool.cost[r]) for r in rows)) / z if z else None
    return rec


def _emit(out, rec):
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps({k: rec[k] for k in ("gen", "n", "Q", "seed", "size")}), flush=True)


if __name__ == "__main__":   # pragma: no cover - the RCA's lanes run it; panel_record and _emit are tested
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
    root, mode = sys.argv[1:3]
    sys.path.insert(0, root)
    import warnings
    warnings.filterwarnings("ignore")
    from benchmarks.studies.supergeo import kstart as ks
    if mode == "panels":
        n, Q, specs, out = int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
        for spec in specs.split(","):
            gen, seed = spec.split(":")
            idx, Y = ks.panel(gen, n, int(seed))
            _emit(out, panel_record(gen, n, Q, int(seed), idx, Y))
    elif mode == "dial_s":
        n, Q, ss, seeds, sigma, out = (int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]),
                                       float(sys.argv[7]), sys.argv[8])
        from benchmarks.studies.supergeo import strata_planted as sp
        for s in (float(v) for v in ss.split(",")):
            for seed in range(seeds):
                YD, _, planted = sp.panel(n, seed, s, sigma)
                idx = np.arange(n)
                rec = panel_record("planted", n, Q, seed, idx, YD, size=n // 2, draws=1)
                from mlsynth.utils.pangeo_helpers import strata
                X = strata.cost_rows(YD, "ss_res")
                P = [np.array(sorted(a + b)) for a, b in planted]
                rec.update(s=s, sigma=sigma, sim_planted=sim(P, X), K_kept_planted=None)
                lab_k, _ = strata.balanced_kmeans(X, strata.split_sizes(n, n // 2), seed=0)
                rec["K_kept_planted"] = kept_share(P, lab_k)
                _emit(out, rec)
    elif mode == "cuts":
        n, Q, specs, out = int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
        for spec in specs.split(","):
            gen, seed = spec.split(":")
            idx, Y = ks.panel(gen, n, int(seed))
            _emit(out, cuts_record(gen, n, Q, int(seed), idx, Y))
    elif mode == "dial_size":
        n, Q, gen, seeds, sizes, out = (int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]),
                                        sys.argv[7], sys.argv[8])
        for size in (int(v) for v in sizes.split(",")):
            for seed in range(seeds):
                idx, Y = ks.panel(gen, n, seed)
                _emit(out, panel_record(gen, n, Q, seed, idx, Y, size=size, draws=1))
