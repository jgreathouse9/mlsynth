"""A design-time warning for the inverted sign-flip interval: contributing pairs counted before the coins.

The RCA of the small-K study (rca_signflip_small.py) found that the inverted interval under-covers the weighted
average effect when one or two pairs carry the estimate's variance and their effects depart from that average. The
count of contributing pairs, (sum (w s)^2)^2 / sum (w s)^4 with s_k the scale of pair k's imbalance, measures the
first condition. Computed from the observed contrasts it does not flag the failure (rca.log, section F). This study
asks whether it does when computed at design time, from the weights and each pair's imbalance scale estimated on
placebo windows of the pre-period, before any coin is tossed. The second condition, how far the dominant pair's
effect departs from the average, is not observable at design time; the warning can only say when coverage of a
varying effect is not assured.

Design. Panels from `inference_signflip_small.panel`: x_k ~ lognormal(0, sx), weights equal or x / sum x, imbalance
h_k = noise x_k N(0, 1). The pre-period gives `windows` placebo contrasts per pair, each an independent draw of the
same imbalance, noise x_k N(0, 1); `placebo_scale` is their root mean square. Per panel the study records the exact
coverage of the weighted average (mean statistic, every coin and every flip), the count at the true scale noise x_k,
and the count at the scale estimated from 4 and from 12 windows.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

from benchmarks.studies.supergeo import inference_signflip_small as sfs
from benchmarks.studies.supergeo import rca_signflip_small as rca

NOISE = 0.1
BAD = 0.93


def placebo_scale(x, windows, rng, *, noise=NOISE) -> np.ndarray:
    """Each pair's imbalance scale, the root mean square of ``windows`` placebo contrasts noise x_k N(0, 1)."""
    if windows < 1:
        raise ValueError(f"windows = {windows}: at least one placebo window is needed.")
    x = np.asarray(x, float)
    draws = noise * x * rng.normal(size=(windows, x.size))
    return np.sqrt(np.mean(draws ** 2, axis=0))


def estimated_pairs(w, scale) -> float:
    """Contributing pairs, (sum (w s)^2)^2 / sum (w s)^4: between 1 and K, free of the scale's units."""
    return rca.contribution_pairs(w, scale)


def panel_row(K, sx, weights, pattern, rng, *, windows=(4, 12)) -> dict:
    """One panel: its exact coverage of the weighted average and its contributing-pairs counts."""
    w, tau, h, x = sfs.panel(K, sx, pattern, weights, rng, noise=NOISE)
    row = dict(K=K, sx=sx, weights=weights, pattern=pattern,
               coverage=sfs.exact_coverage(w, tau, h, "mean", 0.05),
               true_pairs=estimated_pairs(w, NOISE * x))
    for P in windows:
        row[f"est_pairs_{P}"] = estimated_pairs(w, placebo_scale(x, P, rng))
    return row


def _arrays(rows, key):
    if not rows:
        raise ValueError("no rows to summarise.")
    return np.array([r["coverage"] for r in rows]), np.array([r[key] for r in rows])


def threshold_table(rows, key, cutoffs) -> dict:
    """Per cutoff c0, flag the panels whose count ``key`` is below c0: the share flagged, the share of panels with
    coverage below BAD that are flagged (recall), the share of flagged panels below BAD (precision), and the median
    coverage of the panels not flagged."""
    cov, n = _arrays(rows, key)
    bad = cov < BAD
    out = {}
    for c0 in cutoffs:
        f = n < c0
        out[c0] = dict(
            flagged=float(np.mean(f)),
            recall=float(np.sum(f & bad) / bad.sum()) if bad.any() else float("nan"),
            precision=float(np.sum(f & bad) / f.sum()) if f.any() else float("nan"),
            unflagged_median=float(np.median(cov[~f])) if (~f).any() else float("nan"))
    return out


def bin_table(rows, key, edges) -> dict:
    """Per bin [edges[i], edges[i + 1]) of the count ``key``: panels, median and lower-quartile coverage, share
    below BAD."""
    cov, n = _arrays(rows, key)
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        c = cov[(n >= lo) & (n < hi)]
        out[(lo, hi)] = dict(n=int(c.size),
                             median=float(np.median(c)) if c.size else float("nan"),
                             q1=float(np.quantile(c, 0.25)) if c.size else float("nan"),
                             bad=float(np.mean(c < BAD)) if c.size else float("nan"))
    return out


def _cell(args):  # pragma: no cover - the study run
    K, sx, weights, pattern, panels, seed = args
    rng = np.random.default_rng(seed)
    return [panel_row(K, sx, weights, pattern, rng) for _ in range(panels)]


EDGES = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, np.inf)
CUTOFFS = (1.5, 2.0, 2.5, 3.0, 4.0)
KEYS = ("true_pairs", "est_pairs_12", "est_pairs_4")


def _write_summary(f, rows):  # pragma: no cover - the study run
    for label, sub in (("varying effects (lift, lift_skew, lift_size, lift_skew_size)",
                        [r for r in rows if r["pattern"] != "constant"]),
                       ("constant effect", [r for r in rows if r["pattern"] == "constant"])):
        f.write(f"\n## {label}: {len(sub)} panels\n")
        for key in KEYS:
            f.write(f"\n### coverage by {key}\n")
            for (lo, hi), v in bin_table(sub, key, EDGES).items():
                f.write(f"[{lo:.1f}, {hi:.1f})  n {v['n']:5d}  median {v['median']:.3f}  Q1 {v['q1']:.3f}  "
                        f"below {BAD} {v['bad']:.2f}\n")
            f.write(f"\n### flag when {key} < c0\n")
            for c0, v in threshold_table(sub, key, CUTOFFS).items():
                f.write(f"c0 {c0:.1f}  flagged {v['flagged']:.2f}  recall {v['recall']:.2f}  "
                        f"precision {v['precision']:.2f}  unflagged median {v['unflagged_median']:.3f}\n")
    true, est = (np.array([r[k] for r in rows]) for k in ("true_pairs", "est_pairs_12"))
    f.write(f"\n## estimated vs true count: correlation 12 windows "
            f"{np.corrcoef(true, est)[0, 1]:.3f}, 4 windows "
            f"{np.corrcoef(true, [r['est_pairs_4'] for r in rows])[0, 1]:.3f}\n")


def main(argv):  # pragma: no cover - the study run
    from multiprocessing import Pool
    log_path, panels = argv[1], int(argv[2]) if len(argv) > 2 else 200
    seed = 20261210
    cells = [(K, sx, wt, pat, panels, seed + 1000 * K + 100 * int(10 * sx) + 10 * sfs.WEIGHTS.index(wt)
              + sfs.PATTERNS.index(pat))
             for K in (6, 8, 10) for sx in (0.5, 1.0) for wt in sfs.WEIGHTS for pat in sfs.PATTERNS]
    rows = []
    with open(log_path, "w", buffering=1) as f:
        f.write(f"# design-time contributing pairs vs exact coverage of the weighted average (mean statistic); "
                f"{panels} panels a cell, K 6 8 10, sx 0.5 1.0, equal and size weights, every pattern; noise "
                f"{NOISE}, 4 and 12 placebo windows, nominal 0.95, seed {seed} + cell\n")
        t0 = time.perf_counter()
        with Pool(int(os.environ.get("STUDY_PROCS", "4"))) as pool:
            for (K, sx, wt, pat, _, _), cell in zip(cells, pool.imap(_cell, cells)):
                rows.extend(cell)
                cov = np.array([r["coverage"] for r in cell])
                f.write(f"K {K:2d} sx {sx:.1f} weights {wt:5} {pat:14} | median {np.median(cov):.3f} "
                        f"below {BAD} {np.mean(cov < BAD):.2f} | true pairs "
                        f"{np.median([r['true_pairs'] for r in cell]):.2f} | {time.perf_counter() - t0:.0f} s\n")
        _write_summary(f, rows)
        f.write("# done\n")


if __name__ == "__main__":  # pragma: no cover - the study run
    main(sys.argv)
