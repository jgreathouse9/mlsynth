"""The exact split (PANGEO_ROADMAP.md, phase 4b, "LP affinity inside the exact range", item 2): does an arm fall into
independent pieces once the root bound excludes the groups no good design can use?

Every design of cost at most z uses only groups whose reduced cost at the root duals is at most z - L (L the
Lagrangian bound): a design's cost is L plus its groups' reduced costs plus the slack terms, each nonnegative. Read
those groups as links between their markets. When the links fall into several connected pieces, every such design
covers each piece with groups inside it, so the arm is several arms, each solvable alone with its own proof.

Per panel (Q = 2, design window TD): the root LP over every group (``columns.score_columns``, ``columns.root_lp``),
the optimum z (``columns.solve_exact``, every default, proved), and at z (the best case: no incumbent is lower)
and at z (1 + g) for g in GAPS (a 1% or 5% looser incumbent): the surviving groups, their pieces, the largest
piece's share of the markets, and on panels with known communities the share of surviving groups that join two of
them.

Panels:
  twins:<n>:<seed>:<spread>:<mask>  the grouped factor model of the twin test (``strata_twins.panel``): 4 communities,
                                    loadings spread around each community's centre, masking factors shared across them;
  planted:<n>:<seed>:<s>:<sigma>    the planted-design panel (``strata_planted.panel``), groups of four planted;
  disjoint:<n>:<seed>:<Q>           4 communities, each driven by its own 3 AR(1) factors (none shared), loadings
                                    N(1, 0.3^2), unit noise, 52 periods: the strongest community structure, at Q = 1
                                    or 2;
  <path>.npy                        an array (markets, periods), its first TD periods the design window (kept local).

    python -u exact_split.py <out.jsonl> <panel> [<panel> ...]
    python exact_split.py --summary <out.jsonl> ...
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import math
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

Q = 2
TD = 48
GAPS = (0.0, 0.01, 0.05)
K, R, M_EXTRA, TD_TWIN, TH_TWIN, BURN = 4, 4, 2, 52, 52, 200


def twins(n, seed, spread, mask):
    """``strata_twins.panel``: the design window and the community labels."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((R + M_EXTRA, TD_TWIN + TH_TWIN + BURN))
    F = np.zeros_like(e)
    for t in range(1, F.shape[1]):
        F[:, t] = 0.5 * F[:, t - 1] + e[:, t]
    F = F[:, BURN:]
    z = np.repeat(np.arange(K), n // K)
    mu = rng.normal(0, math.sqrt(9 / R), (K, R))
    lam = mu[z] + rng.normal(0, spread * 1.5, (n, R))
    lam_m = rng.normal(0, mask * 1.5, (n, M_EXTRA))
    Y = lam @ F[:R] + lam_m @ F[R:] + rng.standard_normal((n, TD_TWIN + TH_TWIN))
    return Y[:, :TD_TWIN], z


def disjoint(n, seed, r=3, T=52):
    """Communities with no factor in common: the design window and the community labels."""
    rng = np.random.default_rng(seed)
    z = np.repeat(np.arange(K), n // K)
    Y = np.zeros((n, T))
    for c in range(K):
        e = rng.standard_normal((r, T + BURN))
        F = np.zeros_like(e)
        for t in range(1, T + BURN):
            F[:, t] = 0.5 * F[:, t - 1] + e[:, t]
        idx = np.flatnonzero(z == c)
        Y[idx] = rng.normal(1, 0.3, (idx.size, r)) @ F[:, BURN:]
    return Y + rng.standard_normal((n, T)), z


def pieces(members, keep, n):
    """Connected pieces of the markets under the groups ``keep`` (rows of ``members``, padded with -1)."""
    rows, cols = [], []
    for g in members[keep]:
        g = g[g >= 0]
        rows += [int(g[0])] * (g.size - 1)
        cols += [int(u) for u in g[1:]]
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(A, directed=False)


def run(name, YD, labels, log, Q=Q):
    from mlsynth.utils.pangeo_helpers import columns
    n = YD.shape[0]
    t = time.perf_counter()
    pool = columns.score_columns(np.arange(n), YD, Q)
    root = columns.root_lp(pool, columns.min_groups(n, Q, 1))
    t_root = time.perf_counter() - t
    t = time.perf_counter()
    _, rep = columns.solve_exact(np.arange(n), YD, Q)
    z, L = float(rep["objective_value"]), float(root.bound)
    rc = np.asarray(root.reduced_costs)
    for g in GAPS:
        cut = z * (1.0 + g) - L
        keep = np.flatnonzero(rc <= cut + 1e-9 * abs(z))
        m, lab = pieces(pool.members, keep, n)
        sizes = np.bincount(lab)
        rec = dict(kind="split", panel=name, n=n, Q=Q, gap=g, z=z, L=L, root_gap=(z - L) / z, groups=int(len(pool)),
                   survivors=int(keep.size), pieces=int(m), largest_share=float(sizes.max() / n),
                   sizes=sorted((int(s) for s in sizes), reverse=True)[:8], search=str(rep["search"]),
                   root_seconds=t_root, solve_seconds=time.perf_counter() - t)
        if labels is not None:
            mem = pool.members[keep]
            cross = [len(set(labels[g[g >= 0]])) > 1 for g in mem]
            rec["cross_share"] = float(np.mean(cross)) if cross else 0.0
            rec["communities_in_largest"] = int(len(set(labels[lab == np.argmax(sizes)])))
        log(**rec)


def summarize(paths):
    recs = [json.loads(line) for p in paths for line in open(p) if line.strip()]
    print("| panel | n | root gap | gap | survivors / groups | pieces | largest share | cross share |")
    print("|---|---|---|---|---|---|---|---|")
    for r in recs:
        cs = f"{r['cross_share']:.2f}" if "cross_share" in r else "-"
        print(f"| {r['panel']} | {r['n']} | {r['root_gap']:.3%} | {r['gap']:.0%} | {r['survivors']:,} / {r['groups']:,} | "
              f"{r['pieces']} | {r['largest_share']:.2f} | {cs} |")


def main(argv):
    if argv[0] == "--summary":
        summarize(argv[1:])
        return
    out = open(argv[0], "a", buffering=1)

    def log(**kw):
        out.write(json.dumps(kw) + "\n")

    for spec in argv[1:]:
        kind, *p = spec.split(":")
        if kind == "twins":
            YD, z = twins(int(p[0]), int(p[1]), float(p[2]), float(p[3]))
            run(spec, YD, z, log)
        elif kind == "disjoint":
            YD, z = disjoint(int(p[0]), int(p[1]))
            run(spec, YD, z, log, Q=int(p[2]))
        elif kind == "planted":
            import strata_planted
            YD, _, planted = strata_planted.panel(int(p[0]), int(p[1]), float(p[2]), float(p[3]))
            lab = np.empty(YD.shape[0], dtype=int)
            for j, (a, b) in enumerate(planted):
                lab[list(a + b)] = j
            run(spec, YD, lab, log)
        else:
            Y = np.load(spec, allow_pickle=False)
            run(os.path.splitext(os.path.basename(spec))[0], Y[:, :TD], None, log)


if __name__ == "__main__":
    main(sys.argv[1:])
