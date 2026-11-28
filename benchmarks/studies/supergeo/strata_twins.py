"""The twin test for automatic strata (PANGEO_ROADMAP.md, phase 4b): do clustered strata beat random strata of the
same sizes, before and after the exact re-solves across pairs of strata? (No library code.)

Panels: the grouped factor model of the 4b measurements. n markets in K = 4 communities; r = 4 community factors with
loadings spread around each community's centre (sd spread x 1.5) and 2 masking factors with loadings drawn
independently of community (sd mask x 1.5); AR(1) factors with coefficient 0.5 after a burn-in of 200; unit noise.
Design window 52 periods, held out the next 52, Q = 2.
Starts, each a partition into K strata of n / K markets:
  clustered  balanced k-means on the level-removed design-window paths, the rows PANGEO's cost uses: Lloyd's steps
             with the assignment to size slots solved as an assignment problem (Malinen and Franti 2014), RESTARTS
             random starts from a fixed seed, the lowest objective kept;
  twin j     a seeded random partition into the same sizes (the twins of Zhang, Panagiotelis and Li 2024, section
             4.1), j = 0 .. twins - 1;
  oracle     the true communities, for reference.
Each stratum is designed exactly (columns.solve_exact, every default). A pass then takes every pair of strata in
order, solves their union exactly and, when that lowers the in-sample cost, splits the union's groups back into two
strata: a group goes to the stratum holding most of its markets (ties to the smaller), then the smallest groups move
from the larger stratum until the sizes differ by at most <slack>. Passes stop when one lowers the total by less than
0.1%, or after <passes>. The held-out window takes no part in any choice.
Log (<log>, one line per panel and start, written as it ends): MASK SEED START; W the start's within-stratum sum of
squares over the clustered start's; IN0 / OUT0 the start's in-sample and held-out cost over the exact whole-arm
design's; IN / OUT the same after the passes; PASSES; SECONDS for the start's solves and passes.
python -u strata_twins.py <worktree> <log> <n> <seeds> <spread> <passes> <slack> <twins> <mask> [<mask> ...]"""
import os, sys, time, math, itertools, logging, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
wt, LOGP, n, seeds = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
spread0, PASSES, SLACK, TWINS = float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
masks = [float(s) for s in sys.argv[9:]]
sys.path.insert(0, wt)
warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import linear_sum_assignment
from mlsynth.utils.pangeo_helpers import columns

Q, K, r, M_EXTRA, TD, TH, BURN, RESTARTS = 2, 4, 4, 2, 52, 52, 200, 20
log = logging.getLogger("strata_twins"); log.setLevel(logging.INFO); log.propagate = False
fh = logging.FileHandler(LOGP, mode="a"); fh.setFormatter(logging.Formatter("%(message)s")); log.addHandler(fh)
info = log.info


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


def solve(YD, units):
    return columns.solve_exact(np.asarray(sorted(units)), YD, Q)[0]


def within(P, lab):
    return float(sum(((P[lab == k] - P[lab == k].mean(axis=0)) ** 2).sum() for k in np.unique(lab)))


def balanced_kmeans(P, k, seed):
    """Strata of equal size minimising the within-stratum sum of squares: (labels, objective)."""
    size = len(P) // k
    rng = np.random.default_rng(seed); best = None
    for _ in range(RESTARTS):
        C = P[rng.choice(len(P), k, replace=False)]; lab = None
        for _ in range(200):
            D = ((P[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
            new = linear_sum_assignment(np.repeat(D, size, axis=1))[1] // size
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            C = np.stack([P[lab == j].mean(axis=0) for j in range(k)])
        W = within(P, lab)
        if best is None or W < best[1]:
            best = (lab.copy(), W)
    return best


def split(groups, A, B):
    """The union's groups back into two strata near the old ones' sizes."""
    sa, sb = set(A), set(B)
    ga, gb = [], []
    for g in groups:
        ia = sum(u in sa for u in g["members"]); ib = len(g["members"]) - ia
        (ga if (ia > ib or (ia == ib and len(sa) <= len(sb))) else gb).append(g)
    size = lambda gs: sum(len(g["members"]) for g in gs)
    while abs(size(ga) - size(gb)) > SLACK:
        big, small = (ga, gb) if size(ga) > size(gb) else (gb, ga)
        mv = min(big, key=lambda g: len(g["members"]))
        if size(big) - len(mv["members"]) < size(small) + len(mv["members"]) - SLACK:
            break
        del big[next(i for i, g in enumerate(big) if g is mv)]; small.append(mv)
    return ga, gb


def run(YD, YH, lab):
    """Design the strata, then the passes: (in0, out0, in, out, passes) as costs."""
    blocks = [list(np.flatnonzero(lab == j)) for j in np.unique(lab)]
    designs = [solve(YD, b) for b in blocks]
    total = sum(cost(YD, d) for d in designs)
    in0, out0, done = total, sum(cost(YH, d) for d in designs), 0
    for p in range(1, PASSES + 1):
        before = total
        for i, j in itertools.combinations(range(len(blocks)), 2):
            old = cost(YD, designs[i]) + cost(YD, designs[j])
            union = solve(YD, blocks[i] + blocks[j])
            if cost(YD, union) < old - 1e-12:
                ga, gb = split(union, blocks[i], blocks[j])
                blocks[i] = [u for g in ga for u in g["members"]]; blocks[j] = [u for g in gb for u in g["members"]]
                designs[i], designs[j] = ga, gb
        total = sum(cost(YD, d) for d in designs); done = p
        if before - total < 1e-3 * before:
            break
    assert sorted(u for d in designs for g in d for u in g["members"]) == list(range(n))
    return in0, out0, total, sum(cost(YH, d) for d in designs), done


info(f"# n {n}, K {K}, Q {Q}, spread {spread0}, passes <= {PASSES}, slack {SLACK}, twins {TWINS}, restarts {RESTARTS}")
info(f"{'MASK':>4} {'SEED':>4} {'START':>9} {'W':>6} {'IN0':>6} {'OUT0':>6} {'IN':>6} {'OUT':>6} {'PASSES':>6} {'SECONDS':>8}")
for mask in masks:
    for seed in range(seeds):
        YD, YH, z = panel(seed, spread0, mask)
        P = YD - YD.mean(axis=1, keepdims=True)
        ex = solve(YD, range(n)); bi, bo = cost(YD, ex), cost(YH, ex)
        clustered, Wc = balanced_kmeans(P, K, seed)
        starts = [("clustered", clustered)]
        for j in range(TWINS):
            starts.append((f"twin{j}", np.random.default_rng(10_000 * (seed + 1) + j).permutation(np.repeat(np.arange(K), n // K))))
        starts.append(("oracle", z))
        for name, lab in starts:
            t = time.perf_counter()
            in0, out0, fin, fout, done = run(YD, YH, np.asarray(lab))
            info(f"{mask:4.1f} {seed:>4} {name:>9} {within(P, np.asarray(lab)) / Wc:6.2f} {in0 / bi:6.2f} {out0 / bo:6.2f} "
                 f"{fin / bi:6.2f} {fout / bo:6.2f} {done:>6} {time.perf_counter() - t:8.1f}")
info("# done")
