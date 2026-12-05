"""Subspace strata (PANGEO_ROADMAP.md, phase 4b, "Subspace strata"): do strata built by distance to a
low-dimensional affine subspace keep a good design's groups inside one stratum more often than the library's balanced
k-means strata?

Background. A split's gap is sum_i c_i y_i over the level-removed paths, with the c_i summing to zero, so a cheap
group is a set of markets that are nearly affinely dependent: a pair nearly one point, a 1-v-2 triple nearly
collinear (the one at the midpoint), a 2-v-2 group nearly a parallelogram (at Q = 2 a side holds 1 or 2 markets).
Such markets can lie far apart (phase 4c: optimal groups' markets lie 0.88 to 0.95 of the mean distance apart),
which k-means strata cannot keep together. Strata fitted to low-dimensional affine subspaces (Hillebrand et al.,
arXiv 2608.14215v1, the subspace clustering objective without its connectivity graph) might.

Strata, sizes from strata.split_sizes(n, 16) (the library's automatic strata sizes), on strata.cost_rows(Y, "ss_res"):
  km     strata.balanced_kmeans (the library's strata), seed 0;
  subR   ksub of rank R = 1, 2, 3: balanced affine K-subspaces from 20 seeded random balanced starts and the km
         labels, the lowest total residual kept;
  rnd    random strata of the same sizes, the exact expectation (random_kept).
Groups: the exact design (columns.solve_exact, every default, Q = 2) on every panel; on planted panels
(strata_planted.panel) also the planted design.
KEPT: the share of groups whose markets share one stratum; K2, K3, K4 the same by group size; MK the share of
markets in kept groups. SPREAD: the mean pairwise distance within a group over the mean over all pairs, on the
level-removed paths (the phase 4c measure). One JSON line per panel and groups source, written as it ends.

python -u strata_subspace.py <worktree> <log> seasonal <n> <seed> | masini <n> <seed> | planted <n> <seed> <s> <sigma>
"""
import os, sys, time, json, warnings
if __name__ == "__main__":
    # single-threaded runs; set only when run as a script, since a test that imports this module shares the
    # process with numba code that sets its own thread count
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
    sys.path.insert(0, sys.argv[1])
import numpy as np
from scipy.optimize import linear_sum_assignment

Q, CAP, RANKS, RESTARTS = 2, 16, (1, 2, 3), 20


def _residuals(X, lab, k, rank):
    """Squared distance of every row to each stratum's best-fit affine subspace of dimension ``rank``: the stratum's
    mean plus the top ``rank`` right singular vectors of its centred rows (Eckart and Young)."""
    D = np.empty((X.shape[0], k))
    for j in range(k):
        M = X[lab == j]
        mu = M.mean(axis=0)
        V = np.linalg.svd(M - mu, full_matrices=False)[2][:rank]
        R = X - mu
        D[:, j] = (R ** 2).sum(axis=1) - ((R @ V.T) ** 2).sum(axis=1)
    return D


def ksub(X, sizes, rank, *, seed=0, restarts=RESTARTS, starts=(), max_iter=200):
    """Balanced affine K-subspaces: strata of the given sizes, each near one affine subspace of dimension ``rank``.

    Lloyd steps from each start: fit every stratum's subspace, then move the rows to size slots at the least total
    squared distance (linear_sum_assignment, as strata._assign). Neither step raises the total residual, so each run
    ends no worse than its start. Starts: ``restarts`` seeded random labellings with the sizes, then ``starts``.
    Rank 0 is balanced k-means. Returns (labels, total residual of the labels under their own fit)."""
    X = np.asarray(X, float)
    n, sizes = X.shape[0], [int(s) for s in sizes]
    if not sizes or min(sizes) < 1 or sum(sizes) != n:
        raise ValueError(f"sizes {sizes} must be positive and sum to the {n} rows")
    if rank < 0:
        raise ValueError(f"rank {rank} must be at least 0")
    k = len(sizes)
    owner = np.repeat(np.arange(k), sizes)
    rng = np.random.default_rng(seed)
    runs = [owner[rng.permutation(n)] for _ in range(restarts)]
    for s in starts:
        s = np.asarray(s)
        if s.shape != (n,) or not np.array_equal(np.bincount(s, minlength=k)[:k], sizes) or s.max() >= k:
            raise ValueError(f"a start must label the {n} rows with the sizes {sizes}")
        runs.append(s)
    if not runs:
        raise ValueError("no start: restarts is 0 and starts is empty")
    best = None
    for lab in runs:
        for _ in range(max_iter):
            new = owner[linear_sum_assignment(_residuals(X, lab, k, rank)[:, owner])[1]]
            if np.array_equal(new, lab):
                break
            lab = new
        obj = float(_residuals(X, lab, k, rank)[np.arange(n), lab].sum())
        if best is None or obj < best[1]:
            best = (lab.copy(), obj)
    return best


def random_kept(groups, sizes, n):
    """Per group, the probability that strata drawn uniformly at random with the given sizes keep it whole:
    sum_j s_j^(m) / n^(m) for a group of m markets, with falling powers."""
    def fall(a, m):
        p = 1
        for i in range(m):
            p *= max(a - i, 0)
        return p
    return [sum(fall(s, len(g)) for s in sizes) / fall(n, len(g)) for g in groups]


def kept(groups, lab):
    """KEPT (share of groups inside one stratum), K2/K3/K4 (the same by group size, None when no group has the size)
    and MK (share of the groups' markets in kept groups)."""
    if not groups:
        raise ValueError("no groups")
    lab = np.asarray(lab)
    ok = [len(set(lab[list(g)].tolist())) == 1 for g in groups]
    out = {"KEPT": float(np.mean(ok))}
    for m in (2, 3, 4):
        sel = [o for o, g in zip(ok, groups) if len(g) == m]
        out[f"K{m}"] = float(np.mean(sel)) if sel else None
    out["MK"] = sum(len(g) for o, g in zip(ok, groups) if o) / sum(len(g) for g in groups)
    return out


def panel(case, args):  # pragma: no cover - the measurement's inputs, run by main
    """(name, Y, extra groups) for one panel."""
    if case == "seasonal":
        n, seed = int(args[0]), int(args[1])
        from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, prepare_pangeo_inputs
        df = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
        inp = prepare_pangeo_inputs(df=df, outcome="sales", arm="arm", unitid="unit", time="time")
        idx = np.asarray(inp.arm_units["A"])
        return f"seasonal n={n} seed={seed}", np.asarray(inp.Y, float)[idx][:, :42], {}
    if case == "masini":
        import pandas as pd
        n, seed = int(args[0]), int(args[1])
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        d = pd.read_parquet(os.path.join(root, "basedata", "masini_retail_sales.parquet"))
        t0 = d.loc[d.treat == 1, "date"].min()
        d = d[(d.treated_group == 0) & (d.date < t0)]
        wide = d.pivot(index="municipality", columns="date", values="quantity").to_numpy(float)[:, -52:]
        pick = np.sort(np.random.default_rng(seed).choice(wide.shape[0], n, replace=False))
        return f"masini n={n} seed={seed}", wide[pick], {}
    if case == "planted":
        n, seed, s, sigma = int(args[0]), int(args[1]), float(args[2]), float(args[3])
        from benchmarks.studies.supergeo import strata_planted as spl
        YD, _, planted = spl.panel(n, seed, s, sigma)
        return f"planted n={n} seed={seed} s={s} sigma={sigma}", YD, {"planted": [sorted(a + b) for a, b in planted]}
    raise ValueError(f"unknown panel {case}")


def main():  # pragma: no cover - the measurement, run as a script
    warnings.filterwarnings("ignore")
    from mlsynth.utils.pangeo_helpers import columns, strata
    log = open(sys.argv[2], "a", buffering=1)
    name, Y, sources = panel(sys.argv[3], sys.argv[4:])
    n = Y.shape[0]
    sizes = strata.split_sizes(n, CAP)
    X = strata.cost_rows(Y, "ss_res")
    Pc = Y - Y.mean(axis=1, keepdims=True)
    Dm = np.sqrt(((Pc[:, None, :] - Pc[None, :, :]) ** 2).sum(-1))
    dbar = Dm[np.triu_indices(n, 1)].mean()
    t = time.perf_counter()
    res = columns.solve_exact(np.arange(n), Y, Q)
    design = [sorted(int(u) for u in g["members"]) for g in res[0]]
    rep = res[1] if len(res) > 1 else None
    status = {k: rep.get(k) for k in ("status", "search")} if isinstance(rep, dict) else type(rep).__name__
    t_exact = time.perf_counter() - t
    sources = {"exact": design, **sources}
    t = time.perf_counter()
    labs = {"km": strata.balanced_kmeans(X, sizes, seed=0)[0]}
    for r in RANKS:
        labs[f"sub{r}"] = ksub(X, sizes, r, seed=0, starts=(labs["km"],))[0]
    t_strata = time.perf_counter() - t
    for src, groups in sources.items():
        spread = float(np.mean([Dm[np.ix_(g, g)][np.triu_indices(len(g), 1)].mean() / dbar for g in groups]))
        row = {"panel": name, "groups": src, "n": n, "sizes": sizes, "nG": len(groups),
               "shapes": {m: sum(len(g) == m for g in groups) for m in (2, 3, 4)}, "spread": round(spread, 3),
               "rnd": {"KEPT": round(float(np.mean(random_kept(groups, sizes, n))), 3)}}
        for nm, lab in labs.items():
            row[nm] = {k: (round(v, 3) if v is not None else None) for k, v in kept(groups, lab).items()}
        if src == "exact":
            row.update(exact_status=status, t_exact=round(t_exact, 1), t_strata=round(t_strata, 1))
        log.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
