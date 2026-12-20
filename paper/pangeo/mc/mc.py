"""Monte Carlo for the PANGEO methods paper.

python3 -I -u mc.py <root> <dgp> <first_rep> <n_reps> <out.jsonl> [N] [Q2]

Each replication draws one panel of N markets over T0 pre-periods and P test periods from the named DGP, designs it
five ways on the pre-period only (random pairs; the totals objective at Q=1 and Q=2; PANGEO's trajectory objective at
Q=1 and Q=2), orients every group by a fresh fair coin, adds a constant effect tau to every treated market in the test
periods, and scores each design with the library's estimators (augmented DiD with its sign-flip interval; the
design-based DiD with its inverted interval), the totals ratio estimator, and the exact design-based variance of the
DiD estimator over the coins, sum_k w_k^2 Delta_k^2. One JSON line per (replication, design).
"""
import sys, json, time, warnings, zlib
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from mlsynth import PANGEO
from mlsynth.utils.pangeo_helpers import effects as eff

DGP, R0, NR, OUT = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
N = int(sys.argv[6]) if len(sys.argv) > 6 else 24
T0, P = 52, 8
TAU1 = {"mult": 5.0}.get(DGP, 1.0)                     # the alternative: one unit, five under the multiplicative DGP


def panel(rng):
    """(N, T0 + P) uninfluenced outcomes. Levels and shapes drawn independently except in 'mult'."""
    T = T0 + P
    t = np.arange(T)
    mu = 100.0 * rng.lognormal(0.0, 0.8, N)                 # sizes: at N=50 the largest is typically ~6x the median, ~35x the smallest
    eps = rng.normal(0.0, 1.0, (N, T))
    if DGP == "ar1":                                         # three stationary AR(1) factors, rho = 0.5
        f = np.zeros((3, T)); e = rng.normal(0.0, 1.0, (3, T))
        for s in range(1, T):
            f[:, s] = 0.5 * f[:, s - 1] + e[:, s]
        lam = rng.normal(0.0, 1.5, (N, 3))
        return mu[:, None] + lam @ f + eps
    if DGP == "rw":                                          # two random-walk factors and one AR(1)
        f = np.zeros((3, T)); e = rng.normal(0.0, 1.0, (3, T))
        for s in range(1, T):
            f[:2, s] = f[:2, s - 1] + 0.5 * e[:2, s]
            f[2, s] = 0.5 * f[2, s - 1] + e[2, s]
        lam = rng.normal(0.0, 1.0, (N, 3))
        return mu[:, None] + lam @ f + eps
    if DGP == "season":                                      # annual cycle with market-specific phase, plus trend
        amp = rng.uniform(2.0, 6.0, N); ph = rng.uniform(0.0, 2 * np.pi, N); tr = rng.normal(0.0, 0.05, N)
        return mu[:, None] + amp[:, None] * np.sin(2 * np.pi * t / 52.0 + ph[:, None]) + tr[:, None] * t + eps
    if DGP == "mult":                                        # multiplicative: shapes scale with size
        f = np.zeros((2, T)); e = rng.normal(0.0, 1.0, (2, T))
        for s in range(1, T):
            f[:, s] = 0.7 * f[:, s - 1] + e[:, s]
        lam = rng.normal(0.0, 0.02, (N, 2))
        return mu[:, None] * (1.0 + lam @ f) + np.sqrt(mu)[:, None] * 0.1 * eps
    raise SystemExit(f"unknown dgp {DGP}")


def pangeo_groups(Y, q, obj):
    names = [f"m{i:02d}" for i in range(N)]
    df = pd.DataFrame({"unit": np.repeat(names, T0), "time": np.tile(np.arange(T0), N),
                       "sales": Y[:, :T0].ravel(), "arm": "A"})
    r = PANGEO({"df": df, "outcome": "sales", "unitid": "unit", "time": "time", "arm": "arm",
                "max_supergeo_size": q, "objective": obj, "compute_power": True, "power_post_periods": [P],
                "display_graphs": False}).fit()
    pw = r.power.arms["A"] if r.power is not None else None
    pt = pw.points[0] if pw is not None and pw.points else None
    plan = {"mde": float(pt.mde_absolute), "se": float(pt.se), "model": pw.power_model,
            "contributing": float(pt.contributing_pairs)} if pt is not None else None
    a = r.arm_designs["A"] if hasattr(r.arm_designs, "keys") else r.arm_designs[0]
    reps = getattr(r, "mip_reports", None) or {}
    rep = next(iter(reps.values()), None) if isinstance(reps, dict) else (reps[0] if len(reps) else None)
    status = getattr(rep, "status", "no_report") if rep is not None else "no_report"
    idx = {u: i for i, u in enumerate(names)}
    return [([idx[u] for u in p.treatment], [idx[u] for u in p.control]) for p in a.pairs], str(status), plan


def random_pairs(rng):
    p = rng.permutation(N)
    return [([int(p[2 * k])], [int(p[2 * k + 1])]) for k in range(N // 2)], "random", None


def score(groups, Y, rng, plan):
    """Orient each group by a fair coin, then score the design under tau = 0 and tau = TAU1."""
    groups = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in groups]
    w = np.array([len(a) + len(b) for a, b in groups], float)
    wn = w / w.sum()
    pre, post = slice(0, T0), slice(T0, T0 + P)
    gpre = np.array([Y[a, pre].mean(0).mean() - Y[b, pre].mean(0).mean() for a, b in groups])
    gpost0 = np.array([Y[a, post].mean(0).mean() - Y[b, post].mean(0).mean() for a, b in groups])
    delta = gpost0 - gpre                                    # each group's DiD contrast at its "+" orientation
    out = {"K": len(groups), "shapes": sorted(tuple(sorted((len(a), len(b)))) for a, b in groups),
           "design_var": float(np.sum(wn ** 2 * delta ** 2))}   # exact variance of the DiD estimator over the coins
    taus = [("null", 0.0), ("alt", TAU1)]
    if plan is not None and np.isfinite(plan["mde"]):
        taus.append(("mde", plan["mde"]))                    # the design's own planned MDE: the test should reject 80% of the time
    for tag, tau in taus:
        Yt = Y.copy()
        for a, _ in groups:
            Yt[a, post] += tau
        recs = [{"YT_pre": Yt[a, pre].mean(0), "YC_pre": Yt[b, pre].mean(0), "YT_post": Yt[a, post].mean(0),
                 "YC_post": Yt[b, post].mean(0), "weight": float(len(a) + len(b))} for a, b in groups]
        ad = eff._aggregate("arm", recs, 0.05, True, True, rng=np.random.default_rng(1))
        ri = eff._randomization_inference("arm", recs, 0.05, rng=np.random.default_rng(0))
        RT = sum(Yt[a, post].mean(1).sum() for a, _ in groups)
        RC = sum(Yt[b, post].mean(1).sum() for _, b in groups)
        tot = (RT - RC) / sum(len(a) for a, _ in groups)     # the totals ratio estimator, one unit of "spend" per treated market
        dm = float(np.sum(wn * np.array([Yt[a, post].mean() - Yt[b, post].mean() for a, b in groups])))
        out[tag] = {"adid": ad.att, "adid_lo": ad.ci_lower, "adid_hi": ad.ci_upper, "adid_p": ad.p_value,
                    "adid_int": bool(ad.ci_is_interval), "did": ri.att, "did_lo": ri.ci_lower_inverted,
                    "did_hi": ri.ci_upper_inverted, "did_p": ri.p_permutation, "loo_lo": ri.ci_lower,
                    "loo_hi": ri.ci_upper, "tot": float(tot), "dm": dm}
    return out


DESIGNS = (("random", None, None), ("totals_q1", 1, "supergeo_total"), ("totals_q2", 2, "supergeo_total"),
           ("pangeo_q1", 1, "ss_res"), ("pangeo_q2", 2, "ss_res"))
with open(OUT, "a") as fh:
    for rep in range(R0, R0 + NR):
        rng = np.random.default_rng([20261219, zlib.crc32(DGP.encode()), rep])   # crc32: stable across processes, unlike hash()
        Y = panel(rng)
        for name, q, obj in DESIGNS:
            t0 = time.perf_counter()
            groups, status, plan = random_pairs(rng) if q is None else pangeo_groups(Y, q, obj)
            ts = time.perf_counter() - t0
            rec = {"dgp": DGP, "N": N, "rep": rep, "design": name, "status": status, "design_s": ts, "plan": plan}
            rec.update(score(groups, Y, rng, plan))
            fh.write(json.dumps(rec) + "\n"); fh.flush()
        print(DGP, rep, "done", flush=True)
