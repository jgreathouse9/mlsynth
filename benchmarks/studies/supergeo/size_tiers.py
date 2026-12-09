"""Size tiers as strata on size-mixed panels (roadmap, Later: size bands or size tiers).

Markets are sorted by the standard deviation of their demeaned design-window path (their scale) and cut into S
tiers of near-equal count; each tier is designed alone (``columns.solve_exact``, Q = 2), so no group holds markets of
two tiers. Against the unstratified exact design of the whole arm, per panel and S in {2, 3, 4}:

- in-sample cost (the design window, the first TD periods) over the unstratified design's;
- held-out cost (the last TH periods, the same groups and splits) over the unstratified design's;
- seconds;
- the largest within-group scale ratio (max over min sd), and the halves' level imbalance per group,
  |sum of A's levels - sum of B's levels| / (sum of both), its mean over groups.

The unstratified design runs in a spawned child with a time cap (``CAP_SECONDS``); a capped one is reported as such
and the tiers are then compared with each other only.

Panels: ``grouped`` (public, simulated: three latent random-walk paths, noise sd 1, market m scaled by
exp(N(0, logsd))), and any ``.npy`` arrays of shape (markets, periods) given on the command line (kept local).

    python -u size_tiers.py <out.jsonl> grouped:<n>:<seed>:<logsd> ... [path.npy ...]
    python size_tiers.py --summary <out.jsonl> ...
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import math
import multiprocessing as mp
import time

import numpy as np

Q = 2
TD, TH = 48, 12
TIERS = (2, 3, 4)
CAP_SECONDS = 1200


def grouped(n, seed, logsd, T=TD + TH):
    r = np.random.default_rng(seed)
    paths = np.cumsum(r.normal(0, 1, (3, T)), 1) + 20.0
    g = r.integers(0, 3, n)
    return (paths[g] + r.normal(0, 1, (n, T))) * np.exp(r.normal(0, logsd, n))[:, None]


def gcost(Y, a, b):
    dd = Y[list(a)].mean(axis=0) - Y[list(b)].mean(axis=0)
    dd = dd - dd.mean()
    return float(np.dot(dd, dd))


def cost(Y, groups):
    return math.fsum(gcost(Y, g["side_a"], g["side_b"]) for g in groups)


def scale(Y):
    return (Y - Y.mean(axis=1, keepdims=True)).std(axis=1)


def tiers(sd, S):
    return [np.sort(t) for t in np.array_split(np.argsort(sd, kind="stable"), S)]


def _design(idx, YD):
    from mlsynth.utils.pangeo_helpers import columns
    chosen, rep = columns.solve_exact(np.asarray(idx), YD, Q)
    groups = [{"side_a": [int(u) for u in c["side_a"]], "side_b": [int(u) for u in c["side_b"]]} for c in chosen]
    return groups, float(rep["objective_value"]), str(rep["search"])


def describe(YD, YH, groups, sd):
    lv = np.abs(YD.mean(axis=1))
    ratio = max(sd[g["side_a"] + g["side_b"]].max() / sd[g["side_a"] + g["side_b"]].min() for g in groups)
    imb = [abs(lv[g["side_a"]].sum() - lv[g["side_b"]].sum()) / (lv[g["side_a"]].sum() + lv[g["side_b"]].sum())
           for g in groups]
    return {"in_sample": cost(YD, groups), "held_out": cost(YH, groups), "max_sd_ratio": float(ratio),
            "mean_level_imbalance": float(np.mean(imb)), "groups": len(groups)}


def run(name, Y, log):
    YD, YH = Y[:, :TD], Y[:, TD:TD + TH]
    sd = scale(YD)
    n = Y.shape[0]
    log(kind="panel", panel=name, n=n, sd_range=float(sd.max() / sd.min()))
    for S in TIERS:
        t = time.perf_counter()
        groups, ok = [], True
        for idx in tiers(sd, S):
            g, _, search = _design(idx, YD)
            groups += g
            ok &= search == "proved"
        rec = describe(YD, YH, groups, sd)
        log(kind="tiers", panel=name, S=S, proved=bool(ok), seconds=time.perf_counter() - t, **rec)
    t = time.perf_counter()
    with mp.get_context("spawn").Pool(1) as pool:
        job = pool.apply_async(_design, (np.arange(n), YD))
        try:
            groups, obj, search = job.get(timeout=CAP_SECONDS)
        except mp.TimeoutError:
            pool.terminate()
            log(kind="unstratified", panel=name, capped=True, seconds=time.perf_counter() - t)
            return
    rec = describe(YD, YH, groups, sd)
    log(kind="unstratified", panel=name, capped=False, search=search, seconds=time.perf_counter() - t,
        objective=obj, **rec)


def summarize(paths):
    recs = [json.loads(line) for p in paths for line in open(p) if line.strip()]
    base = {r["panel"]: r for r in recs if r["kind"] == "unstratified" and not r["capped"]}
    print("| panel | sd max/min | unstratified s | S | in-sample over unstrat. | held-out over unstrat. | s | max sd ratio | level imbalance |")
    print("|---|---|---|---|---|---|---|---|---|")
    sdr = {r["panel"]: r["sd_range"] for r in recs if r["kind"] == "panel"}
    cap = {r["panel"]: r for r in recs if r["kind"] == "unstratified"}
    for r in recs:
        if r["kind"] != "tiers":
            continue
        b = base.get(r["panel"])
        u = cap.get(r["panel"])
        us = "-" if u is None else ("capped" if u["capped"] else f"{u['seconds']:.0f}")
        ins = f"{r['in_sample'] / b['in_sample']:.3f}" if b else "-"
        ho = f"{r['held_out'] / b['held_out']:.3f}" if b else "-"
        print(f"| {r['panel']} | {sdr[r['panel']]:.0f} | {us} | {r['S']} | {ins} | {ho} | {r['seconds']:.1f} | "
              f"{r['max_sd_ratio']:.1f} | {r['mean_level_imbalance']:.3f} |")
    for p, b in base.items():
        print(f"| {p} | {sdr[p]:.0f} | {b['seconds']:.0f} | 1 | 1 | 1 | {b['seconds']:.1f} | {b['max_sd_ratio']:.1f} | "
              f"{b['mean_level_imbalance']:.3f} |")


def main(argv):
    if argv[0] == "--summary":
        summarize(argv[1:])
        return
    out = open(argv[0], "a", buffering=1)

    def log(**kw):
        out.write(json.dumps(kw) + "\n")

    for spec in argv[1:]:
        if spec.startswith("grouped:"):
            _, n, seed, logsd = spec.split(":")
            run(spec, grouped(int(n), int(seed), float(logsd)), log)
        else:
            Y = np.load(spec, allow_pickle=False)
            run(os.path.splitext(os.path.basename(spec))[0], Y[:, -(TD + TH):], log)


if __name__ == "__main__":
    main(sys.argv[1:])
