"""Affinity strata with free sizes (PANGEO_ROADMAP.md, phase 4b, item 2 of "Detecting strata"): strata built from the
root LP's affinity A (``strata.affinity``) under a size cap, with their number and sizes chosen by the affinity,
compared with the library's balanced k-means strata and with k-means plus Kernighan-Lin on A at the same cap.

Builders (each returns labels 0..S-1, every stratum at most ``cap`` markets):

1. `capped_average`: average-linkage agglomeration on A (the linkage of two clusters is the mean of A over the
   pairs across them), merging the pair of largest positive linkage whose union fits under the cap, until none is
   left; the clusters still apart (zero linkage between every pair that fits) are packed first-fit decreasing into
   strata of at most ``cap``. Average linkage approximates the Moseley-Wang objective within 1/3 (Charikar et al.,
   AISTATS 2019, p. 3, citing Moseley and Wang 2017). The packing is arbitrary among ties, which Aydin et al.
   (WSDM 2016, p. 391) report for agglomeration on graphs with many zero weights.
2. `line_strata`: Aydin, Bateni and Mirrokni's linear embedding (WSDM 2016, sections 3.3 and 5.1): the markets in the
   leaf order of the uncapped average-linkage tree on 1 - A / max A, then the contiguous cut of that order into
   segments of at most ``cap`` that keeps the most affinity (`cut_line`, a dynamic program over cut points; only the
   upper cap of their (1 + alpha) w(V) / k bound, so the number of segments is free). Among cuts that keep the same
   affinity it takes the fewest segments.

`lifetime`: Fred and Jain's number of clusters (Combining multiple clusterings using evidence accumulation, Sec.
III-C, p. 12 of the 2005 manuscript): the k whose range of cut heights in the average-linkage tree on 1 - A / max A
is longest, the 1-cluster range running from the last merge to 1. On an affinity with no structure it gives 1.

Per panel (Q = 2, n markets): the root LP over every group, its primal (``strata_lp.lp_weights``), A, the proved
optimum z, then for each cap in CAPS and each builder: the share of A kept inside the strata, the share of the
optimum's groups inside one stratum, the cost of the strata's own exact designs over z, the cost after the library's
re-solves (``strata.resolve_pairs`` and ``strata.resolve_neighbourhoods``, as ``pipeline._design_on_automatic_strata``
runs them) over z, the strata sizes and seconds.

Panels: planted:<n>:<seed>:<s>:<sigma> (``strata_planted.panel``), twins:<n>:<seed>:<spread>:<mask>
(``exact_split.twins``), disjoint:<n>:<seed> (``exact_split.disjoint``), unequal:<n>:<seed> (the twin model with
communities of n/8, n/4, n/4 and 3n/8 markets), null:<n>:<seed> (the twin model's factors with every market's
loadings drawn alone: no communities).

    python -u strata_affinity.py <out.jsonl> <panel> [<panel> ...]
    python strata_affinity.py --summary <out.jsonl> ...
"""
from __future__ import annotations

import os
import sys
import json
import math
import time

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

Q = 2
CAPS = (16, 24)


def _check(A, cap=None):
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"The affinity must be a square matrix, not shape {A.shape}.")
    if not np.allclose(A, A.T, rtol=0.0, atol=1e-12 * (1.0 + np.abs(A).max(initial=0.0))):
        raise ValueError("The affinity must be symmetric.")
    if np.any(A < 0):
        raise ValueError("The affinity must be non-negative.")
    if cap is not None and int(cap) < 2:
        raise ValueError(f"The cap must be at least 2 markets, not {cap}.")
    if cap is not None and (A.shape[0] < 2 or (int(cap) == 2 and A.shape[0] % 2)):
        raise ValueError(f"{A.shape[0]} markets cannot be split into strata of 2 to {cap} markets (the cap).")
    A = A.copy()
    np.fill_diagonal(A, 0.0)
    return A


def kept_share(A, lab) -> float:
    """The share of the affinity kept inside the strata (1 when A is zero)."""
    A = np.asarray(A, dtype=float)
    lab = np.asarray(lab)
    tot = float(np.triu(A, 1).sum())
    if tot <= 0.0:
        return 1.0
    return float(np.triu(A * (lab[:, None] == lab[None, :]), 1).sum()) / tot


def _relabel(lab):
    _, inv = np.unique(np.asarray(lab), return_inverse=True)
    return inv.astype(int)


def _pack(clusters, cap):
    """First-fit decreasing: the clusters (lists of markets, each at most cap) into strata of at most cap."""
    bins, room = [], []
    for c in sorted(clusters, key=len, reverse=True):
        for b in range(len(bins)):
            if room[b] >= len(c):
                bins[b] += c
                room[b] -= len(c)
                break
        else:
            bins.append(list(c))
            room.append(cap - len(c))
    return bins


def _no_singletons(A, bins, cap):
    """Every stratum of one market joins a stratum with room, else takes the market of a stratum of three or more
    that has the most affinity to it (a stratum of one has no design)."""
    for b in [b for b in bins if len(b) == 1]:
        if len(b) != 1:
            continue
        others = [c for c in bins if c is not b and len(c) < cap and len(c) >= 1]
        if others:
            dest = max(others, key=lambda c: (A[b[0], c].sum(), -len(c)))
            dest += b
            b.clear()
            continue
        donors = [c for c in bins if len(c) >= 3]
        u, src = max(((u, c) for c in donors for u in c), key=lambda t: A[b[0], t[0]])
        src.remove(u)
        b.append(u)
    return [b for b in bins if b]


def capped_average(A, cap: int) -> np.ndarray:
    """Average-linkage agglomeration on A under the cap, then the clusters left packed (module docstring, 1)."""
    A = _check(A, cap)
    cap = int(cap)
    n = A.shape[0]
    members = {i: [i] for i in range(n)}
    S = A.copy()                                  # S[a, b]: sum of A between clusters a and b
    alive = np.ones(n, dtype=bool)
    size = np.ones(n)
    while True:
        L = S / np.outer(size, size)
        ok = alive[:, None] & alive[None, :] & (size[:, None] + size[None, :] <= cap) & (S > 0)
        np.fill_diagonal(ok, False)
        if not ok.any():
            break
        L = np.where(ok, L, -1.0)
        a, b = np.unravel_index(int(np.argmax(L)), L.shape)
        a, b = min(a, b), max(a, b)
        members[a] += members.pop(b)
        size[a] += size[b]
        S[a, :] += S[b, :]
        S[:, a] += S[:, b]
        S[a, a] = 0.0
        S[b, :] = 0.0
        S[:, b] = 0.0
        alive[b] = False
    lab = np.empty(n, dtype=int)
    for j, c in enumerate(_no_singletons(A, _pack(list(members.values()), cap), cap)):
        lab[c] = j
    return _relabel(lab)


def _distance(A):
    m = float(A.max(initial=0.0))
    D = 1.0 - (A / m if m > 0 else A)
    np.fill_diagonal(D, 0.0)
    return squareform(D, checks=False)


def cut_line(A, order, cap: int) -> np.ndarray:
    """The contiguous cut of ``order`` into segments of 2 to ``cap`` markets keeping the most affinity, fewest
    segments among ties: dp[j] = max over j - cap <= i <= j - 2 of dp[i] + W(i, j), W the affinity inside
    order[i:j] (a segment of one market has no design)."""
    A = _check(A, cap)
    cap = int(cap)
    order = np.asarray(order, dtype=int)
    n = order.size
    B = A[np.ix_(order, order)]
    best = np.full(n + 1, -np.inf)
    cnt = np.zeros(n + 1, dtype=int)
    arg = np.zeros(n + 1, dtype=int)
    best[0] = 0.0
    tol = 1e-12 * (1.0 + float(B.sum()))
    for j in range(1, n + 1):
        w = 0.0
        for i in range(j - 1, max(0, j - cap) - 1, -1):
            w += float(B[i, i + 1:j].sum())          # adding market i to the segment order[i+1:j]
            if j - i < 2 or best[i] == -np.inf:     # too short, or no cut reaches i
                continue
            v = best[i] + w
            if v > best[j] + tol or (abs(v - best[j]) <= tol and cnt[i] + 1 < cnt[j]):
                best[j], cnt[j], arg[j] = v, cnt[i] + 1, i
    lab = np.empty(n, dtype=int)
    j, s = n, 0
    while j > 0:
        i = arg[j]
        lab[order[i:j]] = s
        s += 1
        j = i
    return _relabel(lab)


def line_strata(A, cap: int) -> np.ndarray:
    """Aydin et al.'s linear embedding cut under the cap (module docstring, 2)."""
    A = _check(A, cap)
    n = A.shape[0]
    if n == 2:
        return np.zeros(n, dtype=int)
    order = leaves_list(linkage(_distance(A), method="average", optimal_ordering=True))
    return cut_line(A, order, cap)


def lifetime(A):
    """Fred and Jain's number of clusters on the average-linkage tree of 1 - A / max A: (k, longest / second
    longest lifetime)."""
    A = _check(A)
    n = A.shape[0]
    if n < 3:
        return 1, math.inf
    h = np.sort(linkage(_distance(A), method="average")[:, 2])
    h = np.append(h, max(1.0, float(h[-1])))       # the 1-cluster range runs from the last merge to 1
    life = {k: float(h[n - k] - h[n - k - 1]) for k in range(1, n)}
    order = sorted(life, key=lambda k: (-life[k], k))
    first, second = life[order[0]], life[order[1]]
    return order[0], (first / second if second > 0 else math.inf)


# ---- panels -------------------------------------------------------------------------------------------------------

def unequal(n, seed, spread=0.25, mask=0.5):
    """The twin model with communities of n/8, n/4, n/4 and 3n/8 markets: (design window, labels)."""
    import exact_split as es
    if n % 8:
        raise ValueError("n must be a multiple of 8")
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((es.R + es.M_EXTRA, es.TD_TWIN + es.TH_TWIN + es.BURN))
    F = np.zeros_like(e)
    for t in range(1, F.shape[1]):
        F[:, t] = 0.5 * F[:, t - 1] + e[:, t]
    F = F[:, es.BURN:]
    z = np.repeat(np.arange(4), [n // 8, n // 4, n // 4, 3 * n // 8])
    mu = rng.normal(0, math.sqrt(9 / es.R), (4, es.R))
    lam = mu[z] + rng.normal(0, spread * 1.5, (n, es.R))
    lam_m = rng.normal(0, mask * 1.5, (n, es.M_EXTRA))
    Y = lam @ F[:es.R] + lam_m @ F[es.R:] + rng.standard_normal((n, es.TD_TWIN + es.TH_TWIN))
    return Y[:, :es.TD_TWIN], z


def null(n, seed):
    """The twin model's factors, every market's loadings drawn alone (no communities): (design window, None)."""
    import exact_split as es
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((es.R, es.TD_TWIN + es.BURN))
    F = np.zeros_like(e)
    for t in range(1, F.shape[1]):
        F[:, t] = 0.5 * F[:, t - 1] + e[:, t]
    lam = rng.normal(0, math.sqrt(9 / es.R) + 0.375, (n, es.R))
    return lam @ F[:, es.BURN:] + rng.standard_normal((n, es.TD_TWIN)), None


def make(spec):
    import exact_split as es
    kind, *p = spec.split(":")
    if kind == "planted":
        import strata_planted
        YD, _, planted = strata_planted.panel(int(p[0]), int(p[1]), float(p[2]), float(p[3]))
        return YD, None
    if kind == "twins":
        return es.twins(int(p[0]), int(p[1]), float(p[2]), float(p[3]))
    if kind == "disjoint":
        return es.disjoint(int(p[0]), int(p[1]))
    if kind == "unequal":
        return unequal(int(p[0]), int(p[1]))
    if kind == "null":
        return null(int(p[0]), int(p[1]))
    raise ValueError(f"unknown panel {spec}")


# ---- the run ------------------------------------------------------------------------------------------------------

def _designs(YD, lab, exact, cap):
    """(cost of the strata's own designs, cost after the library's re-solves), as the library runs them."""
    from mlsynth.utils.pangeo_helpers import columns, pipeline, strata
    import strata_planted as sp
    blocks = [[int(u) for u in np.flatnonzero(lab == j)] for j in range(int(lab.max()) + 1)]
    designs = [exact(b) for b in blocks]
    c0 = sp.cost(YD, [g for d in designs for g in d])
    blocks, designs, _ = strata.resolve_pairs(
        blocks, designs, exact, fits=lambda m: columns.count_columns(m, Q) <= columns.MAX_COLUMNS, min_groups=1)
    X = strata.cost_rows(YD, "ss_res")
    final, _ = strata.resolve_neighbourhoods([g for d in designs for g in d], X, exact,
                                             min(pipeline.NEIGHBOURHOOD, 2 * cap), min_groups=1)
    return c0, sp.cost(YD, final)


def run(spec, log):
    import strata_lp
    from mlsynth.utils.pangeo_helpers import columns, strata
    YD, comm = make(spec)
    n = YD.shape[0]
    t = time.perf_counter()
    pool = columns.score_columns(np.arange(n), YD, Q)
    k = columns.min_groups(n, Q, 1)
    root = columns.root_lp(pool, k)
    x, rows = strata_lp.lp_weights(pool, root, k)
    A = strata.affinity(pool.members[rows], x, n)
    t_root = time.perf_counter() - t
    exact = lambda units: columns.solve_exact(np.asarray(sorted(units)), YD, Q)[0]
    t = time.perf_counter()
    opt = exact(range(n))
    t_opt = time.perf_counter() - t
    import strata_planted as sp
    z = sp.cost(YD, opt)
    k_life, life_ratio = lifetime(A)
    log(kind="panel", panel=spec, n=n, z=z, root_gap=(z - float(root.bound)) / z, k_lifetime=k_life,
        lifetime_ratio=life_ratio, root_seconds=t_root, opt_seconds=t_opt)
    X = strata.cost_rows(YD, "ss_res")
    for cap in CAPS:
        sizes = strata.split_sizes(n, cap)
        builders = {
            "kmeans": lambda: np.asarray(strata.balanced_kmeans(X, sizes, seed=0)[0]),
            "kmeans_kl": lambda: strata.kl_partition(A, np.asarray(strata.balanced_kmeans(X, sizes, seed=0)[0]), sizes),
            "average": lambda: capped_average(A, cap),
            "line": lambda: line_strata(A, cap),
        }
        for name, build in builders.items():
            t = time.perf_counter()
            lab = _relabel(build())
            t_build = time.perf_counter() - t
            t = time.perf_counter()
            c0, c1 = _designs(YD, lab, exact, cap)
            rec = dict(kind="strata", panel=spec, n=n, cap=cap, method=name, strata=int(lab.max()) + 1,
                       sizes=sorted(np.bincount(lab).tolist(), reverse=True), kept=kept_share(A, lab),
                       opt_whole=float(np.mean([len(set(lab[g["members"]])) == 1 for g in opt])),
                       start_over_z=c0 / z, final_over_z=c1 / z, build_seconds=t_build,
                       solve_seconds=time.perf_counter() - t)
            if comm is not None:
                rec["community_pure"] = float(np.mean([len(set(comm[lab == j])) == 1 for j in range(lab.max() + 1)]))
            log(**rec)


def summarize(paths):
    recs = [json.loads(line) for p in paths for line in open(p) if line.strip()]
    panels = {r["panel"]: r for r in recs if r["kind"] == "panel"}
    print("| panel | root gap | k lifetime | lifetime ratio |")
    print("|---|---|---|---|")
    for p, r in panels.items():
        print(f"| {p} | {r['root_gap']:.2%} | {r['k_lifetime']} | {r['lifetime_ratio']:.2f} |")
    print()
    print("| kind | cap | method | strata | kept | optimum groups whole | start / z (gm) | final / z (gm) | final > z |")
    print("|---|---|---|---|---|---|---|---|---|")
    rows = [r for r in recs if r["kind"] == "strata"]
    keys = sorted({(r["panel"].split(":")[0], r["cap"], r["method"]) for r in rows})
    for kind, cap, m in keys:
        sel = [r for r in rows if r["panel"].split(":")[0] == kind and r["cap"] == cap and r["method"] == m]
        gm = lambda f: math.exp(np.mean([math.log(r[f]) for r in sel]))
        print(f"| {kind} | {cap} | {m} | {np.mean([r['strata'] for r in sel]):.1f} | "
              f"{np.mean([r['kept'] for r in sel]):.2f} | {np.mean([r['opt_whole'] for r in sel]):.2f} | "
              f"{gm('start_over_z'):.3f} | {gm('final_over_z'):.4f} | "
              f"{sum(r['final_over_z'] > 1 + 1e-9 for r in sel)}/{len(sel)} |")


def _one_thread():
    """One thread per runtime for a timed run. Set here, not on import: the test suite imports this module into every
    pytest worker, and a NUMBA_NUM_THREADS set there and later restored away stops numba from compiling."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def main(argv):
    if argv[0] == "--summary":
        summarize(argv[1:])
        return
    out = open(argv[0], "a", buffering=1)

    def log(**kw):
        out.write(json.dumps(kw) + "\n")

    _one_thread()
    for spec in argv[1:]:
        run(spec, log)


if __name__ == "__main__":
    main(sys.argv[1:])
