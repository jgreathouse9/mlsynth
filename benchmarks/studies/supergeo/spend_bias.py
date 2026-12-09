"""Phase 5e acceptance: the go-dark ratio bias against its first-order value, and the cap against the assignments.

Two measurements, both on simulated panels (roadmap, phase 5e, "Acceptance"):

1. Bias. A go-dark cuts each treated market's whole spend over the test window, so the cut is
   ``B(A) = B0 + sum_k A_k g_k / 2`` with ``g_k = S_k+ - S_k-`` the pair's spend gap and ``B0`` half the spend. The
   ratio estimator's error is ``e(A) = sum_k A_k D_k / B(A)``, ``D_k`` the pair's untreated response gap in the test
   window, and to first order ``E e = -sum_k D_k g_k / (2 B0^2)``. A partial go-dark cuts each treated market by the
   fraction ``B / S_treated`` chosen after the draw, so the cut is a fixed ``B``; for every fraction to be at most 1,
   ``B`` is at most the least cut ``sum_k min(S_k+, S_k-)``, and the error ``sum_k A_k D_k / B`` has mean zero.

   By Cauchy-Schwarz, ``|sum_k D_k g_k| / (2 B0^2) <= (sqrt(sum g^2) / (2 B0)) * (sqrt(sum D^2) / B0)``: the first-order
   bias is at most the cut's coefficient of variation ``cv = sd(B) / B0`` times the estimator's first-order standard
   deviation. The study measures the bias, the first-order value and that bound, and the root mean squared error of
   the two designs of the change, on panels where spend tracks response.

2. Cap. On a 180-market arm of pairs, the share of assignments whose go-dark cut is over a cap, for the design
   without limits and the design within ``budget_cap`` (:func:`.budget.design_within_limits`), and the cost of each on
   held-out weeks (the variance the MDE is a multiple of).

Run: ``python -m benchmarks.studies.supergeo.spend_bias [--quick]``. Progress goes line by line to
``spend_bias_results/progress_<part>.log``; the tables to ``spend_bias_results/results_<part>.md``
(``--part bias``, ``cap`` or ``all``).
"""

from __future__ import annotations

import argparse
import itertools
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from mlsynth.utils.pangeo_helpers.budget import BudgetLimits, design_cut, design_within_limits, pairs_bounds

OUT = Path(__file__).with_name("spend_bias_results")
W_DESIGN, W_HOLD, W_TEST = 52, 13, 8


def panel(n, rng, spend_noise, track):
    """Weekly response and spend of ``n`` markets over design, held-out and test weeks. Sizes are log-normal; response
    is size times a level with a common factor, a market loading and noise. Spend is size times a log-normal factor of
    spread ``spend_noise`` (spend that follows size) or, with ``track``, the market's own test-window response times
    that factor (spend that follows sales, the case where the gaps move together most)."""
    t = W_DESIGN + W_HOLD + W_TEST
    size = np.exp(rng.normal(0.0, 1.0, n))
    factor = np.cumsum(rng.normal(0.0, 0.05, t))
    load = rng.normal(1.0, 0.3, n)
    y = size[:, None] * (1.0 + np.outer(load, factor) + rng.normal(0.0, 0.08, (n, t)))
    mult = np.exp(rng.normal(0.0, spend_noise, n))
    base = y[:, -W_TEST:].mean(axis=1) if track else size
    sp = (0.1 * base * mult)[:, None] * np.exp(rng.normal(0.0, 0.05, (n, t)))
    return y, sp


def sorted_pairs(total):
    """Neighbours in sorted order of design-window total (the closed form under ``supergeo_total``)."""
    o = np.argsort(total, kind="stable")
    o = o[: o.size - o.size % 2]
    return o[0::2], o[1::2]


def coin_moments(d, g, b0, draws, rng, chunk=20000):
    """Monte Carlo mean and sd of ``sum A d / (b0 + sum A g / 2)`` and of ``sum A d / b0`` over fair coins."""
    s1 = s2 = p1 = p2 = 0.0
    done = 0
    while done < draws:
        m = min(chunk, draws - done)
        a = rng.choice((-1.0, 1.0), size=(m, d.size))
        num = a @ d
        e = num / (b0 + a @ g / 2.0)
        s1 += e.sum(); s2 += (e * e).sum(); p1 += num.sum(); p2 += (num * num).sum()
        done += m
    mean = s1 / draws
    return mean, math.sqrt(s2 / draws - mean * mean), math.sqrt(p2 / draws) / b0


def exact_mean(d, g, b0):
    """The mean over all 2^K assignments (small K only)."""
    tot = 0.0
    for a in itertools.product((-1.0, 1.0), repeat=d.size):
        a = np.array(a)
        tot += (a @ d) / (b0 + a @ g / 2.0)
    return tot / 2 ** d.size


def bias_table(log, quick):
    rows = []
    settings = [(n, sn, tr) for n in (20, 60, 180) for sn, tr in ((0.1, False), (0.5, False), (0.5, True), (0.1, True))]
    panels = 20 if quick else 100
    draws = 20000 if quick else 200000
    for n, sn, tr in settings:
        rng = np.random.default_rng([5, n, int(sn * 10), int(tr)])
        acc = []
        for p in range(panels):
            y, sp = panel(n, rng, sn, tr)
            a, b = sorted_pairs(y[:, :W_DESIGN].sum(axis=1))
            yt, st = y[:, -W_TEST:].sum(axis=1), sp[:, -W_TEST:].sum(axis=1)
            d, g = yt[a] - yt[b], st[a] - st[b]
            b0 = (st[a] + st[b]).sum() / 2.0
            first = -(d @ g) / (2.0 * b0 * b0)
            cv = math.sqrt(g @ g) / (2.0 * b0)
            mean, sd, _ = coin_moments(d, g, b0, draws, rng)
            sd_first = math.sqrt(d @ d) / b0
            least = np.minimum(st[a], st[b]).sum()
            sd_partial = math.sqrt(d @ d) / least             # partial go-dark at the least cut: unbiased
            acc.append((mean, first, sd, cv, sd_first, sd_partial, math.sqrt(mean * mean + sd * sd),
                        np.corrcoef(d, g)[0, 1]))
        acc = np.array(acc)
        mc_se = acc[:, 2] / math.sqrt(draws)
        r = dict(n=n, spend_noise=sn, track=tr, panels=panels, draws=draws,
                 bias_over_sd=np.median(np.abs(acc[:, 0]) / acc[:, 2]),
                 bias_over_sd_max=np.max(np.abs(acc[:, 0]) / acc[:, 2]),
                 first_rel_err=np.median(np.abs(acc[:, 0] - acc[:, 1]) / np.maximum(np.abs(acc[:, 0]), mc_se)),
                 within_mc=np.mean(np.abs(acc[:, 0] - acc[:, 1]) <= 3 * np.hypot(mc_se, 0.0)),
                 cv=np.median(acc[:, 3]), bound_holds=np.mean(np.abs(acc[:, 1]) <= acc[:, 3] * acc[:, 4] * (1 + 1e-12)),
                 corr=np.median(acc[:, 7]),
                 rmse_ratio=np.median(acc[:, 5] / acc[:, 6]))
        rows.append(r)
        log(f"bias n={n} spend_noise={sn} track={tr}: |bias|/sd median {r['bias_over_sd']:.4f} max "
            f"{r['bias_over_sd_max']:.4f}, cv {r['cv']:.4f}, corr(D,g) {r['corr']:.2f}, first-order within 3 MC se "
            f"{r['within_mc']:.2f}, bound holds {r['bound_holds']:.2f}, rmse partial/full {r['rmse_ratio']:.3f}")
    # the first-order value against the exact mean over every assignment, at K = 10
    rng = np.random.default_rng(11)
    ex = []
    for p in range(5 if quick else 30):
        y, sp = panel(20, rng, 0.5, True)
        a, b = sorted_pairs(y[:, :W_DESIGN].sum(axis=1))
        yt, st = y[:, -W_TEST:].sum(axis=1), sp[:, -W_TEST:].sum(axis=1)
        d, g = yt[a] - yt[b], st[a] - st[b]
        b0 = (st[a] + st[b]).sum() / 2.0
        m = exact_mean(d, g, b0)
        ex.append((m, -(d @ g) / (2.0 * b0 * b0)))
    ex = np.array(ex)
    log(f"exact K=10: median |exact - first-order| / |exact| {np.median(np.abs(ex[:, 0] - ex[:, 1]) / np.abs(ex[:, 0])):.4f}")
    return rows, ex


CAP_SECONDS = 900


def _capped(idx, ypre, spend, cap):
    """The capped design, or ``(None, error name)`` when no design meets the cap."""
    try:
        return design_within_limits(idx, ypre, 1, spend, BudgetLimits(cap=cap), objective="supergeo_total")[0], ""
    except Exception as exc:
        return None, f"refused ({type(exc).__name__})"


def cap_table(log, quick):
    rng = np.random.default_rng(180)
    n = 60 if quick else 180
    y, sp = panel(n, rng, 0.5, False)
    ypre, yhold = y[:, :W_DESIGN], y[:, W_DESIGN:W_DESIGN + W_HOLD]
    spend = sp[:, :W_DESIGN].sum(axis=1)
    total = spend.sum()
    idx = np.arange(n)

    def held(chosen):
        return math.fsum((yhold[c["side_a"]].sum() - yhold[c["side_b"]].sum()) ** 2 for c in chosen)

    def over(chosen, cap, draws=200000):
        ha = np.array([spend[c["side_a"]].sum() for c in chosen]); hb = np.array([spend[c["side_b"]].sum() for c in chosen])
        a = rng.random((draws, ha.size)) < 0.5
        cut = np.where(a, ha, hb).sum(axis=1)
        return float(np.mean(cut > cap))

    t0 = time.perf_counter()
    base, _ = design_within_limits(idx, ypre, 1, spend, BudgetLimits(), objective="supergeo_total")
    most, least, sd = design_cut(base, spend)
    log(f"cap n={n}: unconstrained most {most / total:.4f} S, least {least / total:.4f} S, sd {sd / total:.4f} S, "
        f"{time.perf_counter() - t0:.1f} s")
    reach = pairs_bounds(spend)[0] / total               # the least most any pairing reaches (closed form)
    log(f"cap n={n}: the least most any pairing reaches {reach:.4f} S; largest market {spend.max() / total:.4f} S")
    rows = []
    # loosest first; each cap's solve runs in a child process stopped after CAP_SECONDS, since the MIP at the
    # least reachable cap ran two hours at 180 markets without finishing
    for frac in [0.40] + [reach + t * (most / total - reach) for t in (0.75, 0.5, 0.25, 0.0)]:
        frac = math.ceil(frac * 1e4) / 1e4          # rounded up, so the least reachable cap stays reachable
        cap = frac * total
        t0 = time.perf_counter()
        with mp.get_context("spawn").Pool(1) as pool:
            job = pool.apply_async(_capped, (idx, ypre, spend, cap))
            try:
                chosen, refused = job.get(timeout=CAP_SECONDS)
            except mp.TimeoutError:
                chosen, refused = None, f"timed out at {CAP_SECONDS} s"
        if chosen is None:                                # the cap below S / 2 is refused
            rows.append(dict(cap=frac, refused=refused, over_base=over(base, cap)))
            log(f"cap {frac}: {refused}; unconstrained over it in {rows[-1]['over_base']:.3f}")
            continue
        r = dict(cap=frac, refused="", over_base=over(base, cap), over_cap=over(chosen, cap),
                 most=design_cut(chosen, spend)[0] / total, held_ratio=held(chosen) / held(base),
                 seconds=time.perf_counter() - t0)
        rows.append(r)
        log(f"cap {frac}: unconstrained over it {r['over_base']:.3f}, capped over it {r['over_cap']:.3f}, most "
            f"{r['most']:.4f} S, held-out cost ratio {r['held_ratio']:.3f} (MDE x{math.sqrt(r['held_ratio']):.3f}), "
            f"{r['seconds']:.1f} s")
    return dict(n=n, most=most / total, least=least / total, sd=sd / total, reach=reach), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--part", choices=("bias", "cap", "all"), default="all")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    fh = open(OUT / f"progress_{args.part}.log", "w", buffering=1)

    def log(s):
        fh.write(s + "\n")

    bias, ex = bias_table(log, args.quick) if args.part in ("bias", "all") else ([], None)
    base, caps = cap_table(log, args.quick) if args.part in ("cap", "all") else (None, [])
    with open(OUT / f"results_{args.part}.md", "w") as f:
        f.write("# Go-dark bias and the cap (phase 5e acceptance)\n\n")
        if bias:
            f.write("| n | spend noise | spend tracks sales | corr(D, g) | cut cv | abs bias / sd (median) | (max) "
                    "| first-order within 3 MC se | CS bound holds | rmse partial / full |\n"
                    "|---|---|---|---|---|---|---|---|---|---|\n")
            for r in bias:
                f.write(f"| {r['n']} | {r['spend_noise']} | {r['track']} | {r['corr']:.2f} | {r['cv']:.4f} | "
                        f"{r['bias_over_sd']:.4f} | {r['bias_over_sd_max']:.4f} | {r['within_mc']:.2f} | "
                        f"{r['bound_holds']:.2f} | {r['rmse_ratio']:.3f} |\n")
            f.write(f"\nExact mean over all 2^10 assignments against first order ({len(ex)} panels, n = 20, spend "
                    f"tracks sales): median relative difference "
                    f"{np.median(np.abs(ex[:, 0] - ex[:, 1]) / np.abs(ex[:, 0])):.4f}.\n\n")
        if base:
            f.write(f"Cap, n = {base['n']}: unconstrained most {base['most']:.4f} S, least {base['least']:.4f} S, "
                    f"sd {base['sd']:.4f} S; the least most any pairing reaches {base['reach']:.4f} S.\n\n"
                    "| cap / S | refused | unconstrained over cap | capped over cap | most / S | held-out cost ratio "
                    "| seconds |\n|---|---|---|---|---|---|---|\n")
            for r in caps:
                if r["refused"]:
                    f.write(f"| {r['cap']} | {r['refused']} | {r['over_base']:.3f} | | | | |\n")
                else:
                    f.write(f"| {r['cap']} | | {r['over_base']:.3f} | {r['over_cap']:.3f} | {r['most']:.4f} | "
                            f"{r['held_ratio']:.3f} | {r['seconds']:.1f} |\n")
    fh.close()


if __name__ == "__main__":
    main()
