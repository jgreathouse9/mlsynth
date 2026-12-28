"""Three cities of ten stores, each city its own linear factor model: designs with and without strata, exact and
automatic (PANGEO_ROADMAP.md, phase 4b, "Within cities or across them"). No library code.

python -u strata_cities.py <worktree> <log> <seeds> [Q]

Per store i in city c, week t = 0..103:
  y_it = level_i + g_i N_t + lam_i' F_ct + beta_i W_ct + A_i sin(2 pi t / 52 + phi_i) + B_i cos(2 pi t / 4.33 + psi_i)
         + city event E_ct + city-specific terms + e_it,
N_t national AR(1) (0.8), F_ct city factors AR(1) (0.7), W_ct city weather 10 sin(2 pi t / 52 + w_c) + AR(1) noise,
E_ct shocks with probability 0.05 and geometric decay, e_it AR(1) (0.3). Two store types per city (5 and 5) whose
loadings, weather sensitivities and promotion lifts differ.
  city 0 seasonal: one factor, A ~ 6, beta ~ 0.1, sigma 1
  city 1 weather:  two factors, A ~ 2, beta 0.4 (type 0) / 1.2 (type 1), sigma 1.5
  city 2 trend:    three factors, store trends, promotions every 13 weeks with type lifts 3 / 8, sigma U(0.5, 2)
Designs at Q (default 2), frac_E 0.7 (73 design weeks, 31 held out):
  exact      no strata, the exact path (the reference optimum)
  city       strata = city, exact within each
  city/5     strata = city, max_stratum_size 5 (automatic within each city)
  auto/10    no strata, max_stratum_size 10: the split across cities seeds the exact search (the default)
  split/10   the same with seed_exact_search=False: the split's design alone
Log line per seed and design: in-sample and held-out cost over the exact design's, the exact search's status and
certified gap where it ran, seconds, pairs crossing a city, pairs, and the automatic strata's stability figure."""
import os, sys, time, math, logging, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
wt, LOGP, SEEDS = sys.argv[1], sys.argv[2], int(sys.argv[3])
Q = int(sys.argv[4]) if len(sys.argv) > 4 else 2
sys.path.insert(0, wt)
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from mlsynth import PANGEO

T, NC, NS = 104, 3, 10
log = logging.getLogger("cities"); log.setLevel(logging.INFO); log.propagate = False
fh = logging.FileHandler(LOGP, mode="a"); fh.setFormatter(logging.Formatter("%(message)s")); log.addHandler(fh)


def ar1(rng, n, phi, sd, burn=100):
    x = np.zeros(n + burn)
    for t in range(1, n + burn):
        x[t] = phi * x[t - 1] + rng.normal(0, sd)
    return x[burn:]


def panel(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    N = ar1(rng, T, 0.8, 1.0)
    rows, types = [], {}
    spec = [dict(k=1, A=6.0, beta=(0.1, 0.1), sigma=lambda: 1.0),
            dict(k=2, A=2.0, beta=(0.4, 1.2), sigma=lambda: 1.5),
            dict(k=3, A=1.0, beta=(0.2, 0.2), sigma=lambda: rng.uniform(0.5, 2.0))]
    for c in range(NC):
        s = spec[c]
        F = np.stack([ar1(rng, T, 0.7, 1.0) for _ in range(s["k"])])
        W = 10 * np.sin(2 * np.pi * t / 52 + rng.uniform(0, 2 * np.pi)) + ar1(rng, T, 0.6, 2.0)
        E = np.zeros(T)
        for u in range(T):
            E[u] = (0.7 * E[u - 1] if u else 0.0) + (rng.normal(5, 2) if rng.random() < 0.05 else 0.0)
        phase = rng.uniform(0, 2 * np.pi)
        for i in range(NS):
            ty = int(i >= NS // 2)
            lam = rng.normal(1.0 if ty == 0 else -0.5, 0.2, s["k"]) * 3
            y = (rng.normal(100, 20) + rng.normal(1, 0.3) * N + lam @ F
                 + rng.normal(s["beta"][ty], 0.05) * W
                 + rng.normal(s["A"], 0.5) * np.sin(2 * np.pi * t / 52 + phase + rng.normal(0, 0.3))
                 + rng.normal(1.0, 0.3) * np.cos(2 * np.pi * t / 4.33 + rng.uniform(0, 2 * np.pi))
                 + rng.normal(1, 0.2) * E + ar1(rng, T, 0.3, s["sigma"]()))
            if c == 2:
                y = y + rng.normal(0.05, 0.03) * t + (3.0 if ty == 0 else 8.0) * ((t % 13) < 2)
            u = f"c{c}s{i}"
            types[u] = (c, ty)
            rows += [(u, int(w), float(y[w]), "A", f"city{c}") for w in t]
    return pd.DataFrame(rows, columns=["store", "week", "sales", "arm", "city"]), types


def costs(df, res, n_E):
    Y = df.pivot(index="store", columns="week", values="sales")
    out = []
    for win in (slice(0, n_E), slice(n_E, T)):
        tot = 0.0
        for p in res.arm_designs["A"].pairs:
            d = Y.loc[p.treatment].to_numpy()[:, win].mean(axis=0) - Y.loc[p.control].to_numpy()[:, win].mean(axis=0)
            d = d - d.mean()
            tot += float(d @ d)
        out.append(tot)
    return out


def rand(a, b):
    a, b = np.asarray(a), np.asarray(b)
    iu = np.triu_indices(a.size, 1)
    return float(np.mean((a[:, None] == a[None, :])[iu] == (b[:, None] == b[None, :])[iu]))


DESIGNS = [("exact", {}), ("city", {"strata": "city"}), ("city/5", {"strata": "city", "max_stratum_size": 5}),
           ("auto/10", {"max_stratum_size": 10}),
           ("split/10", {"max_stratum_size": 10, "seed_exact_search": False})]
info = log.info
info(f"# {NC} cities x {NS} stores, T {T}, Q {Q}, frac_E 0.7, seeds {SEEDS}")
info(f"{'SEED':>4} {'DESIGN':>8} {'IN':>6} {'OUT':>6} {'STATUS':>14} {'GAP':>7} {'SECONDS':>8} {'CROSS':>5} "
     f"{'PAIRS':>5} {'STAB':>5}")
for seed in range(SEEDS):
    df, types = panel(seed)
    n_E = int(round(0.7 * T))
    ref = None
    for name, kw in DESIGNS:
        cfg = dict(df=df, outcome="sales", arm="arm", unitid="store", time="week", max_supergeo_size=Q,
                   compute_power=False, display_graphs=False, refit_design=False, **kw)
        t0 = time.perf_counter()
        res = PANGEO(cfg).fit()
        sec = time.perf_counter() - t0
        cin, cout = costs(df, res, n_E)
        if ref is None:
            ref = (cin, cout)
        cross = sum(len({types[u][0] for u in p.treatment + p.control}) > 1 for p in res.arm_designs["A"].pairs)
        stab = ""
        if res.automatic_strata:
            stab = f"{np.mean([r.stability for r in res.automatic_strata.values()]):5.2f}"
        rep = res.mip_reports.get("A")
        status = rep.status if rep is not None else ("strata" if res.stratum_reports else "split")
        gap = "" if rep is None or rep.proven_gap is None else f"{rep.proven_gap:7.2%}"
        info(f"{seed:>4} {name:>8} {cin / ref[0]:6.3f} {cout / ref[1]:6.3f} {status:>14} {gap:>7} {sec:8.1f} {cross:>5} "
             f"{len(res.arm_designs['A'].pairs):>5} {stab:>5}")
info("# done")
