"""Automatic strata on panels with a planted design (PANGEO_ROADMAP.md, phase 4b, simulations A and C).

A asks whether the clustering keeps the groups of a known good design inside one stratum, and what the design costs
against the exact whole-arm design and the planted one. C asks what each design does to the effect estimate.

The panel. n markets (a multiple of 4) in n / 4 planted groups of four. Group g has a centre loading c_g and two
deviation loadings d_g, d'_g, each N(0, I_r); its markets load c_g + s d_g, c_g - s d_g (side a) and
c_g + s d'_g, c_g - s d'_g (side b) on r AR(1) factors (coefficient 0.5, burn-in 200), plus N(0, sigma^2) noise per
market and period. Both sides of a group then average c_g' F_t in every period, so without noise the planted design
costs zero under ``ss_res`` and is optimal. The dial s sets how far a group's markets lie from one another: at s = 0
the four share one path, and as s grows the four spread around their centre, a large and a small market on each
side. SIM, reported per panel, is the mean squared distance between markets of one planted group over the mean over
all pairs, on the level-removed design-window paths: near 0 the planted partners are near neighbours, near 1 they
are as far apart as markets drawn at random.

Designs, Q = 2 (groups of 2 to 4 markets), all on the design window of TD periods:
  exact     the whole arm by columns.solve_exact, every default (the reference cost);
  planted   the planted groups, side a and side b as planted;
  clu0      balanced k-means strata of at most 16 markets on the cost's rows (the library's automatic strata), each
            designed exactly, no re-solves;
  clu       clu0 after the library's re-solves over pairs of strata and over neighbourhoods; asserted equal to
            pipeline._design_on_automatic_strata on the same panel;
  rnd0/rnd  the same with the strata drawn at random in the same sizes (one seeded draw per panel): the placebo;
  anti0/anti the same with anticlustered strata (strata_anti.anticluster: the within-stratum sum of squares on the
            cost's rows maximised, each stratum a miniature of the arm);
  lp0/lp    the same with LP-guided strata (strata_lp.lp_strata: the affinity of the root LP's groups kept inside
            the strata maximised, from the clustered strata).

A, per panel and design (log lines "A"): KEPT, the share of planted groups whose four markets share a stratum (strata
designs only); FOUND, the share of planted groups that are groups of the design; IN and OUT, the design's cost on the
design window and on the TH held-out periods over the exact design's.

C, per panel and design (log lines "C"): TP post periods follow the design window (the first TP of the held-out
periods). For each of REPS coin draws (one fair coin per group, the library's randomization) the treated side gains
delta in every post period. Estimators: the library's design-based contrast (effects._randomization_inference: the
treated-size-weighted mean of within-group difference-in-differences, matched-pair standard error with a t
critical value, sign-flip p-value) and the program Augmented DiD (effects._aggregate). Both are linear in the treated
side's post values, so an additive delta shifts the estimate by exactly delta and leaves the standard errors as they
are; bias, RMSE and coverage come from the draws at delta = 0, and power at each delta from the sign-flip and ADID
p-values recomputed on the shifted data. Reported: RMSE of each estimator (over the planted design's RMSE), bias,
coverage of the 95% intervals, rejection rate at delta = 0 (size) and at each delta in DELTAS (power).

python -u strata_planted.py <worktree> <log> <n> <seed0> <seeds> <sigma> <s> [<s> ...]"""
import os, sys, time, math, logging, warnings
if __name__ == "__main__":
    # single-threaded runs; set only when run as a script, since a test that imports this module shares the
    # process with numba code that sets its own thread count
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
    wt = sys.argv[1]
    sys.path.insert(0, wt)
warnings.filterwarnings("ignore")
import numpy as np

Q, r, TD, TH, TP, BURN, CAP = 2, 4, 52, 52, 13, 200, 16
REPS, ALPHA, DELTAS = 400, 0.05, (0.1, 0.2, 0.4)


def panel(n, seed, s, sigma):
    """(YD, YH, planted): design window, held-out window, planted groups as (side_a, side_b) index tuples."""
    if n < 4 or n % 4:
        raise ValueError("n must be a positive multiple of 4")
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((r, TD + TH + BURN)); F = np.zeros_like(e)
    for t in range(1, F.shape[1]):
        F[:, t] = 0.5 * F[:, t - 1] + e[:, t]
    F = F[:, BURN:]
    G = n // 4
    c, d, d2 = (rng.standard_normal((G, r)) for _ in range(3))
    lam = np.empty((n, r))
    lam[0::4], lam[1::4] = c + s * d, c - s * d
    lam[2::4], lam[3::4] = c + s * d2, c - s * d2
    perm = rng.permutation(n)                       # market order carries no information
    lam_p = np.empty_like(lam); lam_p[perm] = lam
    Y = lam_p @ F + sigma * rng.standard_normal((n, TD + TH))
    planted = [((int(perm[4 * g]), int(perm[4 * g + 1])), (int(perm[4 * g + 2]), int(perm[4 * g + 3])))
               for g in range(G)]
    return Y[:, :TD], Y[:, TD:], planted


def gcost(Y, a, b):
    dd = Y[list(a)].mean(axis=0) - Y[list(b)].mean(axis=0); dd = dd - dd.mean()
    return float(np.dot(dd, dd))


def cost(Y, groups):
    return math.fsum(gcost(Y, g["side_a"], g["side_b"]) for g in groups)


def as_groups(planted):
    return [{"members": sorted(a + b), "side_a": list(a), "side_b": list(b)} for a, b in planted]


def similarity(YD, planted):
    P = YD - YD.mean(axis=1, keepdims=True)
    D = ((P[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)
    n = len(P); allm = D[np.triu_indices(n, 1)].mean()
    w = [D[i, j] for a, b in planted for i in a + b for j in a + b if i < j]
    return float(np.mean(w) / allm)


def kept(planted, lab):
    return float(np.mean([len({int(lab[u]) for u in a + b}) == 1 for a, b in planted]))


def found(planted, groups):
    have = {frozenset(g["members"]) for g in groups}
    return float(np.mean([frozenset(a + b) in have for a, b in planted]))


def records(YD, YP, groups, coins, delta):
    """The library's per-group records (effects._pair_records' layout) for one coin draw, delta added to the treated
    side in every post period."""
    recs = []
    for g, flip in zip(groups, coins):
        t, c = (g["side_a"], g["side_b"]) if flip else (g["side_b"], g["side_a"])
        recs.append({"YT_pre": YD[list(t)].mean(axis=0), "YC_pre": YD[list(c)].mean(axis=0),
                     "YT_post": YP[list(t)].mean(axis=0) + delta, "YC_post": YP[list(c)].mean(axis=0),
                     "weight": len(t)})
    return recs


def evaluate(YD, YP, groups, seed):
    """C for one design: dict of RMSE, bias, coverage and rejection rates over REPS coin draws."""
    from mlsynth.utils.pangeo_helpers import effects
    rng = np.random.default_rng(seed)
    est = {"ri": [], "adid": []}; cover = {"ri": [], "adid": []}
    rej = {(k, dl): [] for k in ("ri", "adid") for dl in (0.0,) + DELTAS}
    for _ in range(REPS):
        coins = rng.integers(0, 2, size=len(groups)).astype(bool)
        for dl in (0.0,) + DELTAS:
            recs = records(YD, YP, groups, coins, dl)
            ri = effects._randomization_inference("program", recs, ALPHA, rng=np.random.default_rng(0))
            ad = effects._aggregate("program", recs, ALPHA, True, True, rng=np.random.default_rng(1))
            rej[("ri", dl)].append(ri.p_permutation <= ALPHA)
            rej[("adid", dl)].append(ad.p_value <= ALPHA)
            if dl == 0.0:
                est["ri"].append(ri.att); est["adid"].append(ad.att)
                cover["ri"].append(ri.ci_lower <= 0.0 <= ri.ci_upper)
                cover["adid"].append(ad.ci_lower <= 0.0 <= ad.ci_upper)
    out = {}
    for k in ("ri", "adid"):
        x = np.asarray(est[k])
        out[k] = {"rmse": float(np.sqrt(np.mean(x ** 2))), "bias": float(x.mean()), "cover": float(np.mean(cover[k])),
                  "rej": {dl: float(np.mean(rej[(k, dl)])) for dl in (0.0,) + DELTAS}}
    return out


def strata_designs(YD, labels, exact):
    """(start, after re-solves) on the strata ``labels``, by the library's own pieces in pipeline's order."""
    from mlsynth.utils.pangeo_helpers import columns, strata, pipeline
    X = strata.cost_rows(YD, "ss_res")
    blocks = [[int(u) for u in np.flatnonzero(labels == j)] for j in range(int(labels.max()) + 1)]
    designs = [exact(b) for b in blocks]
    start = [g for dsg in designs for g in dsg]
    blocks, designs, _ = strata.resolve_pairs(
        blocks, designs, exact, fits=lambda m: columns.count_columns(m, Q) <= columns.MAX_COLUMNS, min_groups=1)
    limit = min(pipeline.NEIGHBOURHOOD, 2 * CAP)
    final, _ = strata.resolve_neighbourhoods([g for dsg in designs for g in dsg], X, exact, limit, min_groups=1)
    return start, final


def main():
    from mlsynth.utils.pangeo_helpers import columns, strata, pipeline
    LOGP, n, seed0, seeds, sigma = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
    dials = [float(x) for x in sys.argv[7:]]
    log = logging.getLogger("strata_planted"); log.setLevel(logging.INFO); log.propagate = False
    fh = logging.FileHandler(LOGP, mode="a"); fh.setFormatter(logging.Formatter("%(message)s")); log.addHandler(fh)
    info = log.info
    info(f"# n {n}, Q {Q}, r {r}, TD {TD}, TH {TH}, TP {TP}, strata of at most {CAP}, sigma {sigma}, reps {REPS}, "
         f"deltas {DELTAS}")
    for s in dials:
        for seed in range(seed0, seed0 + seeds):
            t0 = time.perf_counter()
            YD, YH, planted = panel(n, seed, s, sigma)
            YP = YH[:, :TP]
            exact = lambda units: columns.solve_exact(np.asarray(sorted(units)), YD, Q)[0]
            t = time.perf_counter(); ex = exact(range(n)); t_ex = time.perf_counter() - t
            sizes = strata.split_sizes(n, CAP)
            X = strata.cost_rows(YD, "ss_res")
            lab_c = strata.balanced_kmeans(X, sizes, seed=0)[0]
            lab_r = np.random.default_rng(7919 * (seed + 1)).permutation(np.repeat(np.arange(len(sizes)), sizes))
            t = time.perf_counter(); c0, c1 = strata_designs(YD, np.asarray(lab_c), exact); t_c = time.perf_counter() - t
            h = TD // 2
            halves = (strata.cost_rows(YD[:, :h], "ss_res"), strata.cost_rows(YD[:, h:], "ss_res"))
            lib = pipeline._design_on_automatic_strata(np.arange(n), exact, X, halves, Q, None, 1, "A")[0]
            assert abs(cost(YD, lib) - cost(YD, c1)) <= 1e-9 * max(1.0, cost(YD, c1)), "drifted from the library"
            t = time.perf_counter(); r0, r1 = strata_designs(YD, lab_r, exact); t_r = time.perf_counter() - t
            from benchmarks.studies.supergeo.strata_anti import anticluster
            t = time.perf_counter(); lab_a = anticluster(X, sizes, seed=0)[0]
            a0, a1 = strata_designs(YD, lab_a, exact); t_a = time.perf_counter() - t
            from benchmarks.studies.supergeo.strata_lp import lp_strata
            t = time.perf_counter()
            pool_w = columns.score_columns(np.arange(n), YD, Q); k_w = columns.min_groups(n, Q, 1)
            lab_l = lp_strata(pool_w, columns.root_lp(pool_w, k_w), k_w, X, sizes)
            l0, l1 = strata_designs(YD, lab_l, exact); t_l = time.perf_counter() - t
            designs = {"exact": (ex, None), "planted": (as_groups(planted), None), "clu0": (c0, lab_c),
                       "clu": (c1, lab_c), "rnd0": (r0, lab_r), "rnd": (r1, lab_r), "anti0": (a0, lab_a),
                       "anti": (a1, lab_a), "lp0": (l0, lab_l), "lp": (l1, lab_l)}
            bi, bo = cost(YD, ex), cost(YH, ex)
            sim = similarity(YD, planted)
            ev = {k: evaluate(YD, YP, g, 1000 + seed) for k, (g, _) in designs.items()}
            base = ev["planted"]
            for k, (g, lab) in designs.items():
                kp = f"{kept(planted, lab):.3f}" if lab is not None else "  -  "
                info(f"A s {s:4.2f} seed {seed:2d} sim {sim:5.3f} {k:>7} kept {kp} found {found(planted, g):.3f} "
                     f"in {cost(YD, g) / bi:6.3f} out {cost(YH, g) / bo:6.3f} groups {len(g):3d}")
            for k in designs:
                for est in ("ri", "adid"):
                    e = ev[k][est]
                    rj = " ".join(f"{e['rej'][dl]:.3f}" for dl in (0.0,) + DELTAS)
                    info(f"C s {s:4.2f} seed {seed:2d} {k:>7} {est:>4} rmse {e['rmse']:7.4f} rel {e['rmse'] / base[est]['rmse']:6.3f} "
                         f"bias {e['bias']:+7.4f} cover {e['cover']:.3f} rej {rj}")
            info(f"T s {s:4.2f} seed {seed:2d} exact {t_ex:.1f} s clu {t_c:.1f} s rnd {t_r:.1f} s anti {t_a:.1f} s lp {t_l:.1f} s "
                 f"total {time.perf_counter() - t0:.1f} s")
    info("# done")


if __name__ == "__main__":
    main()
