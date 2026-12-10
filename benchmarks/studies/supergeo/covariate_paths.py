"""Time-varying covariate paths in PANGEO's design cost, illustrated at 28 markets.

Each market has three weekly series: sales (the KPI), temperature and rainfall. The design should pair markets
whose sales move together and whose weather moves together, since a market whose weather diverges from its
partner's after launch carries a sales gap the treatment did not cause.

Cost. Each series is centred per market over the design window, scaled to sales' pooled standard deviation,
weighted (sales 1, temperature and rainfall ``w`` each) and stacked along time into one row per market. PANGEO's
scorer on the stacked rows is then the sum over series of ``w_v`` times the squared gap of that series, since
each block's gap has mean zero and the fitted level is zero (``stacked_cost`` checks this against the
per-series sum). ``w = 0`` is today's design on sales alone. The design is the exact optimum of each arm
(``columns.solve_exact``, Q = 2: groups of 2 to 4 markets).

Panel (from the partial Tucker experiment, scratch ``q34/tucker_poc.py``). 28 markets in 4 climate communities
of 7. Three seasonal factors: the annual cycle (sine and cosine, period 52) and a persistent weather shock
(AR(1), 0.7). Temperature and rainfall load on them with community loadings plus a market spread (sd 0.5),
plus noise (sd 0.5). Sales load on the same factors (community loadings plus spread), on 2 demand factors (AR(1),
0.5; community loadings plus spread), on 2 masking factors whose loadings ignore the community (sd 1.5), plus
noise (sd 1). Design window 52 weeks, held out the next 52.

Measured per arm and seed: the share of groups whose halves hold the same climate communities, and the share
whose markets all share one; the in-sample sales
cost and the held-out sales, temperature and rainfall costs of the chosen groups, each over the sales-only
design's; and the solve time.

Run: ``python -I covariate_paths.py <repo root> <out.jsonl> <first seed> <seeds>``;
``python -I covariate_paths.py <repo root> --summary <out.jsonl>``.
"""
import json
import math
import sys
import time

import numpy as np

N, K, TD, TH, BURN, Q = 28, 4, 52, 52, 200, 2
SERIES = ("sales", "temperature", "rainfall")
WEIGHTS = (0.0, 0.25, 1.0)


def _ar1(rng, k, T, phi):
    e = rng.standard_normal((k, T + BURN))
    F = np.zeros_like(e)
    for t in range(1, F.shape[1]):
        F[:, t] = phi * F[:, t - 1] + e[:, t]
    return F[:, BURN:]


def panel(seed, n=N, k=K, spread=0.5, mask=1.0):
    """Design and held-out arrays, markets x weeks x series (sales, temperature, rainfall), and each market's
    climate community."""
    rng = np.random.default_rng(seed)
    T = TD + TH
    t = np.arange(T)
    S = np.vstack([np.sin(2 * np.pi * t / 52), np.cos(2 * np.pi * t / 52), _ar1(rng, 1, T, 0.7)])
    G, M = _ar1(rng, 2, T, 0.5), _ar1(rng, 2, T, 0.5)
    z = np.repeat(np.arange(k), n // k)
    load = lambda d: rng.normal(0, 1.5, (k, d))[z] + rng.normal(0, spread, (n, d))
    lt, lr, ls, lg = load(3), load(3), load(3), load(2)
    lm = rng.normal(0, mask * 1.5, (n, 2))
    temp = lt @ S + 0.5 * rng.standard_normal((n, T)) + rng.normal(15, 5, (n, 1))
    rain = lr @ S + 0.5 * rng.standard_normal((n, T)) + rng.normal(3, 1, (n, 1))
    sales = ls @ S + lg @ G + lm @ M + rng.standard_normal((n, T)) + rng.normal(100, 20, (n, 1))
    X = np.stack([sales, temp, rain], axis=2)
    return X[:, :TD], X[:, TD:], z


def prepare(XD, XH, w):
    """Each series centred per market (in its own window), scaled to sales' pooled design-window sd and by the
    square root of its weight (sales 1, the covariates ``w`` each). Returns the design and held-out arrays."""
    if w < 0:
        raise ValueError("a covariate weight must be nonnegative")
    CD = XD - XD.mean(axis=1, keepdims=True)
    CH = XH - XH.mean(axis=1, keepdims=True)
    sd = CD.reshape(-1, CD.shape[2]).std(axis=0)
    if np.any(sd <= 0):
        raise ValueError("a series is constant over the design window")
    wv = np.array([1.0] + [float(w)] * (CD.shape[2] - 1))
    f = np.sqrt(wv) * sd[0] / sd
    return CD * f, CH * f


def stack(C):
    """Markets x (series x weeks): each series' block in turn along time."""
    return np.ascontiguousarray(C.transpose(0, 2, 1).reshape(C.shape[0], -1))


def gap_cost(Y, side_a, side_b):
    """The squared norm of the level-removed gap of the halves' mean paths."""
    d = Y[list(side_a)].mean(axis=0) - Y[list(side_b)].mean(axis=0)
    d = d - d.mean()
    return float(d @ d)


def stacked_cost(C, side_a, side_b):
    """The stacked rows' cost of one split, and the per-series sum it equals."""
    whole = gap_cost(stack(C), side_a, side_b)
    parts = sum(gap_cost(C[:, :, v], side_a, side_b) for v in range(C.shape[2]))
    return whole, parts


def design_cost(Y, groups):
    return math.fsum(gap_cost(Y, g["side_a"], g["side_b"]) for g in groups)


def same_community(groups, z):
    """The share of groups whose markets all share a community."""
    if not groups:
        raise ValueError("no groups")
    return sum(len({int(z[u]) for u in g["members"]}) == 1 for g in groups) / len(groups)


def balanced_halves(groups, z):
    """The share of groups whose two halves hold the same communities, counted with multiplicity: each treated
    market has a control market from its own climate."""
    if not groups:
        raise ValueError("no groups")
    key = lambda side: sorted(int(z[u]) for u in side)
    return sum(key(g["side_a"]) == key(g["side_b"]) for g in groups) / len(groups)


def run(seed, log):  # pragma: no cover - the study run itself, measured by its log
    from mlsynth.utils.pangeo_helpers import columns
    XD, XH, z = panel(seed)
    sales_D, sales_H = prepare(XD, XH, 0.0)
    _, ref_H = prepare(XD, XH, 1.0)  # held-out series at equal weight, for the weather costs
    base = None
    for w in WEIGHTS:
        CD, _ = prepare(XD, XH, w)
        t = time.perf_counter()
        groups, d = columns.solve_exact(np.arange(N), stack(CD), Q)
        secs = time.perf_counter() - t
        costs = dict(in_sales=design_cost(sales_D[:, :, 0], groups), out_sales=design_cost(sales_H[:, :, 0], groups),
                     out_temperature=design_cost(ref_H[:, :, 1], groups),
                     out_rainfall=design_cost(ref_H[:, :, 2], groups))
        if base is None:
            base = costs
        log(seed=seed, w=w, status=str(d.get("status")), groups=len(groups), seconds=secs,
            same_community=same_community(groups, z), balanced=balanced_halves(groups, z), **costs,
            **{f"{k}_ratio": costs[k] / base[k] for k in costs})


def summarize(path):  # pragma: no cover - prints the study's table
    recs = [json.loads(line) for line in open(path) if line.strip()]
    gm = lambda v: math.exp(sum(math.log(a) for a in v) / len(v))
    seeds = sorted({r["seed"] for r in recs})
    print(f"{len(seeds)} seeds, {N} markets in {K} climate communities, Q = {Q}")
    print()
    print("| weather weight w | halves from the same communities | groups in one community | in-sample sales | held-out sales | held-out temperature | "
          "held-out rainfall | lower held-out sales | seconds |")
    print("|---|---|---|---|---|---|---|---|---|")
    for w in WEIGHTS:
        rs = [r for r in recs if r["w"] == w]
        lower = sum(r["out_sales_ratio"] < 1 - 1e-9 for r in rs)
        print(f"| {w} | {np.mean([r['balanced'] for r in rs]):.2f} | {np.mean([r['same_community'] for r in rs]):.2f} | {gm([r['in_sales_ratio'] for r in rs]):.3f} | "
              f"{gm([r['out_sales_ratio'] for r in rs]):.3f} | {gm([r['out_temperature_ratio'] for r in rs]):.3f} | "
              f"{gm([r['out_rainfall_ratio'] for r in rs]):.3f} | {lower} of {len(rs)} | "
              f"{np.mean([r['seconds'] for r in rs]):.1f} |")


def main(argv):  # pragma: no cover - entry point
    sys.path.insert(0, argv[0])
    if argv[1] == "--summary":
        summarize(argv[2])
        return
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        import os
        os.environ.setdefault(v, "1")
    out, first, count = argv[1], int(argv[2]), int(argv[3])
    fh = open(out, "a", buffering=1)
    for seed in range(first, first + count):
        run(seed, lambda **kw: fh.write(json.dumps(kw) + "\n"))
        sys.stderr.write(f"seed {seed}\n")
        sys.stderr.flush()


if __name__ == "__main__":  # pragma: no cover - entry point
    main(sys.argv[1:])
