"""Closing the twin test's held-out gap: the split design against the exact whole-arm design, one lever at a time
(PANGEO_ROADMAP.md, phase 4b, "Closing the twin test's gap"). No library code.

python -u strata_gap.py <worktree> <log> <seeds> <mask> [<mask> ...]

Panels: the grouped factor model of strata_twins.py (64 markets, 4 communities, r = 4 community factors with loadings
spread 0.25 x 1.5 around each community's centre, 2 masking factors of sd mask x 1.5, AR(1) 0.5, unit noise; design
window 52 periods, held out the next 52), Q = 2. Every variant uses the library's own balanced_kmeans, resolve_pairs,
resolve_neighbourhoods and solve_exact on the level-removed design-window rows; the neighbourhoods are limited as the
pipeline limits them, to min(NEIGHBOURHOOD, 2 x cap) markets.
  base       cap 16 (four strata), at most 6 passes, stop under 0.1%           (the twin test's setting)
  passes     cap 16, at most 30 passes, stop only when a pass changes nothing
  seeds5     cap 16, k-means from seeds 0..4, each repaired, the lowest in-sample cost kept
  cap22      cap 22 (three strata of 21 or 22), 6 passes                      (the library's own regime: 3 strata)
  cap32      cap 32 (two strata of 32), 6 passes; their union is the whole arm, so the re-solve is the exact design
  hood16     base, then the neighbourhood re-solves                           (the library's default)
  hood22     cap22, then the neighbourhood re-solves
Logged per panel and variant: in-sample and held-out cost over the exact whole-arm design's, passes (sweeps for the
neighbourhood variants), unions (neighbourhoods) kept, seconds."""
import os, sys, time, math, logging, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
wt, LOGP, SEEDS = sys.argv[1], sys.argv[2], int(sys.argv[3])
masks = [float(m) for m in sys.argv[4:]]
sys.path.insert(0, wt)
warnings.filterwarnings("ignore")
import numpy as np
from mlsynth.utils.pangeo_helpers import columns, strata
from mlsynth.utils.pangeo_helpers.pipeline import NEIGHBOURHOOD

n, K, r, M_EXTRA, TD, TH, BURN, Q = 64, 4, 4, 2, 52, 52, 200, 2
log = logging.getLogger("gap"); log.setLevel(logging.INFO); log.propagate = False
fh = logging.FileHandler(LOGP, mode="a"); fh.setFormatter(logging.Formatter("%(message)s")); log.addHandler(fh)


def panel(seed, spread, mask):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((r + M_EXTRA, TD + TH + BURN)); F = np.zeros_like(e)
    for t in range(1, F.shape[1]):
        F[:, t] = 0.5 * F[:, t - 1] + e[:, t]
    F = F[:, BURN:]
    z = np.repeat(np.arange(K), n // K)
    mu = rng.normal(0, math.sqrt(9 / r), (K, r))
    lam = mu[z] + rng.normal(0, spread * 1.5, (n, r))
    lam_m = rng.normal(0, mask * 1.5, (n, M_EXTRA))
    Y = lam @ F[:r] + lam_m @ F[r:] + rng.standard_normal((n, TD + TH))
    return Y[:, :TD], Y[:, TD:], z


def gcost(Y, a, b):
    d = Y[a].mean(axis=0) - Y[b].mean(axis=0); d = d - d.mean()
    return float(np.dot(d, d))


def cost(Y, groups):
    return math.fsum(gcost(Y, g["side_a"], g["side_b"]) for g in groups)


def split(YD, cap, seed, passes, tol, hood=False):
    X = strata.cost_rows(YD, "ss_res")
    sizes = strata.split_sizes(n, cap)
    lab, _ = strata.balanced_kmeans(X, sizes, seed=seed)
    blocks = [[int(u) for u in np.flatnonzero(lab == j)] for j in range(len(sizes))]
    exact = lambda units: columns.solve_exact(np.asarray(sorted(units)), YD, Q)[0]
    designs = [exact(b) for b in blocks]
    _, designs, rec = strata.resolve_pairs(blocks, designs, exact, fits=lambda m: True, passes=passes, tol=tol)
    groups = [g for d in designs for g in d]
    if hood:
        groups, h = strata.resolve_neighbourhoods(groups, X, exact, min(NEIGHBOURHOOD, 2 * cap))
        rec = dict(rec, passes=h["sweeps"], moves=h["moves"])
    return groups, rec


VARIANTS = [("base", dict(cap=16, seeds=[0], passes=6, tol=1e-3)),
            ("passes", dict(cap=16, seeds=[0], passes=30, tol=0.0)),
            ("seeds5", dict(cap=16, seeds=[0, 1, 2, 3, 4], passes=6, tol=1e-3)),
            ("cap22", dict(cap=22, seeds=[0], passes=6, tol=1e-3)),
            ("cap32", dict(cap=32, seeds=[0], passes=6, tol=1e-3)),
            ("hood16", dict(cap=16, seeds=[0], passes=6, tol=1e-3, hood=True)),
            ("hood22", dict(cap=22, seeds=[0], passes=6, tol=1e-3, hood=True))]
log.info(f"# n {n}, Q {Q}, seeds {SEEDS}, masks {masks}")
log.info(f"{'MASK':>4} {'SEED':>4} {'VARIANT':>8} {'IN':>6} {'OUT':>6} {'PASSES':>6} {'MOVES':>5} {'SECONDS':>8}")
for mask in masks:
    for seed in range(SEEDS):
        YD, YH, _ = panel(seed, 0.25, mask)
        t = time.perf_counter()
        ex = columns.solve_exact(np.arange(n), YD, Q)[0]
        log.info(f"{mask:4.1f} {seed:>4} {'exact':>8} {1.0:6.3f} {1.0:6.3f} {'':>6} {'':>5} {time.perf_counter() - t:8.1f}")
        bi, bo = cost(YD, ex), cost(YH, ex)
        for name, v in VARIANTS:
            t = time.perf_counter()
            best = None
            for s in v["seeds"]:
                g, rec = split(YD, v["cap"], s, v["passes"], v["tol"], v.get("hood", False))
                if best is None or cost(YD, g) < cost(YD, best[0]):
                    best = (g, rec)
            g, rec = best
            log.info(f"{mask:4.1f} {seed:>4} {name:>8} {cost(YD, g) / bi:6.3f} {cost(YH, g) / bo:6.3f} {rec['passes']:>6} "
                     f"{rec['moves']:>5} {time.perf_counter() - t:8.1f}")
log.info("# done")
