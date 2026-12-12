"""E2: strata as a make-up constraint. A group is kept when the two halves of its best split draw the same number of
markets from each stratum. The exact design over the kept groups against the whole-arm optimum, with the true strata
and with the strata balanced k-means recovers.
Panel: the grouped factor model of twelve.py (K communities, no masking). python makeup.py <n> <K> <seeds> <spread ...>"""
import os, sys, math, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, strata, vtree
n, K, seeds, Q, r, TD, BURN = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), 2, 4, 52, 200
def panel(seed, spread):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((r, TD + BURN)); F = np.zeros_like(e)
    for t in range(1, F.shape[1]): F[:, t] = 0.5 * F[:, t - 1] + e[:, t]
    z = np.repeat(np.arange(K), n // K)
    lam = rng.normal(0, math.sqrt(9 / r), (K, r))[z] + rng.normal(0, spread * 1.5, (n, r))
    return lam @ F[:, BURN:] + rng.standard_normal((n, TD)), z
def balanced(pool, lab):
    mem = np.asarray(pool.members); side = np.asarray(pool.side_a); keep = []
    for j in range(len(pool)):
        m = mem[j][mem[j] >= 0]; a = np.array([(int(side[j]) >> p) & 1 for p in range(m.size)], bool)
        if np.array_equal(np.bincount(lab[m[a]], minlength=K), np.bincount(lab[m[~a]], minlength=K)): keep.append(j)
    return np.array(keep, dtype=np.int64)
print(f"{n} markets, {K} true strata of {n // K}, {seeds} panels a row")
print("spread | groups kept (true strata) | cost / optimum, true strata: mean (worst), panels equal to the optimum | "
      "the same with k-means strata | panels where k-means strata are the true ones")
for spread in map(float, sys.argv[4:]):
    out = {"true": [], "kmeans": []}; kept, rec = [], 0
    for seed in range(seeds):
        Y, z = panel(seed, spread); idx = np.arange(n)
        pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
        opt = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**7)
        assert opt.status == "proved"
        lab, _ = strata.balanced_kmeans(strata.cost_rows(Y, "ss_res"), [n // K] * K, seed=0)
        rec += len({(a, b) for a, b in zip(z, lab)}) == K
        for name, s in (("true", z), ("kmeans", np.asarray(lab))):
            keep = balanced(pool, s)
            if name == "true": kept.append(keep.size / len(pool))
            res = vtree.search(pool, root, keep, k, np.inf, 10**7)
            out[name].append(res.upper / opt.upper if res.rows.size else np.inf)
    def col(v):
        v = np.array(v); fin = v[np.isfinite(v)]
        return (f"{fin.mean():.3f} ({fin.max():.3f}), {int((v < 1 + 1e-9).sum())}/{seeds}"
                + (f", no design {int((~np.isfinite(v)).sum())}" if fin.size < v.size else ""))
    print(f"{spread:5.2f} | {100 * np.mean(kept):5.1f}% | {col(out['true'])} | {col(out['kmeans'])} | {rec}/{seeds}", flush=True)
