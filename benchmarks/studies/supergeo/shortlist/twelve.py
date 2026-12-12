"""Twelve markets with strata known in advance: does balanced k-means on the cost's rows recover them, and what does
the design that stays inside the strata cost against the whole-arm optimum?
Panel: the grouped factor model of strata_twins.py (K communities, r = 4 community factors, loadings spread around
the community's centre with sd spread x 1.5, AR(1) factors, unit noise, 52 design periods), no masking factors.
python twelve.py <K> <seeds> <spread> [<spread> ...]"""
import os, sys, math, itertools, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, strata
n, K, seeds, Q, r, TD, BURN = 12, int(sys.argv[1]), int(sys.argv[2]), 2, 4, 52, 200
def panel(seed, spread):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((r, TD + BURN)); F = np.zeros_like(e)
    for t in range(1, F.shape[1]): F[:, t] = 0.5 * F[:, t - 1] + e[:, t]
    z = np.repeat(np.arange(K), n // K)
    lam = rng.normal(0, math.sqrt(9 / r), (K, r))[z] + rng.normal(0, spread * 1.5, (n, r))
    return lam @ F[:, BURN:] + rng.standard_normal((n, TD)), z
def exact(Y, units):
    d, info = columns.solve_exact(np.asarray(sorted(units)), Y, Q)
    return d, float(info["objective_value"])
def same(a, b):                                    # the two partitions are the same up to the labels' names
    return len({(x, y) for x, y in zip(a, b)}) == len(set(a))
print(f"{n} markets, {K} true strata of {n // K}, groups of 2 to 4, {seeds} panels a row")
print("spread | strata recovered exactly | mean Rand | optimum's groups inside a true stratum | "
      "cost inside true strata / optimum | cost inside k-means strata / optimum (mean; worst)")
for spread in map(float, sys.argv[3:]):
    rec, rand, ins, rt, rk, comp = [], [], [], [], [], []
    for seed in range(seeds):
        Y, z = panel(seed, spread); idx = np.arange(n)
        X = strata.cost_rows(Y, "ss_res")
        lab, _ = strata.balanced_kmeans(X, [n // K] * K, seed=0)
        rec.append(same(z, lab)); rand.append(strata.rand_agreement(z, lab))
        d, opt = exact(Y, idx)
        ins.append(np.mean([len({z[int(u)] for u in g["members"]}) == 1 for g in d]))
        comp.append(np.mean([sorted(z[int(u)] for u in g["side_a"]) == sorted(z[int(u)] for u in g["side_b"]) for g in d]))
        rt.append(sum(exact(Y, idx[z == j])[1] for j in range(K)) / opt)
        rk.append(sum(exact(Y, idx[lab == j])[1] for j in range(K)) / opt)
    print(f"{spread:5.2f}  | {sum(rec):2d}/{seeds} | {np.mean(rand):.3f} | {100 * np.mean(ins):5.1f}% | "
          f"{np.mean(rt):.3f} (worst {np.max(rt):.3f}) | {np.mean(rk):.3f} (worst {np.max(rk):.3f}) | halves of equal strata make-up {100 * np.mean(comp):5.1f}%", flush=True)
