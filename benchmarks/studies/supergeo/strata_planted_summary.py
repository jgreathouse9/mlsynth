"""Tables from strata_planted.py logs: means over seeds per (sigma, s, design).
python strata_planted_summary.py <log> [<log> ...]"""
import re, sys
from collections import defaultdict
import numpy as np

A = defaultdict(list); C = defaultdict(list); SIM = defaultdict(list); TT = defaultdict(list)
for path in sys.argv[1:]:
    sigma = None
    for line in open(path):
        m = re.search(r"sigma ([\d.]+)", line) if line.startswith("#") else None
        if m:
            sigma = float(m.group(1)); continue
        f = line.split()
        if not f:
            continue
        if f[0] == "A":
            s, seed, sim, k = float(f[2]), int(f[4]), float(f[6]), f[7]
            kept = float("nan") if f[9] == "-" else float(f[9])
            fo, i, o = float(f[-7]), float(f[-5]), float(f[-3])
            A[(sigma, s, k)].append((kept, fo, i, o))
            if k == "exact":
                SIM[(sigma, s)].append(sim)
        elif f[0] == "C":
            s, k, est = float(f[2]), f[5], f[6]
            rel, bias, cover = float(f[10]), float(f[12]), float(f[14])
            rej = [float(x) for x in f[16:]]
            C[(sigma, s, k, est)].append((float(f[8]), rel, bias, cover, *rej))
        elif f[0] == "T":
            TT[(sigma, float(f[2]))].append(tuple(float(f[i]) for i in (6, 9, 12, 15, 18) if f[i - 1] != "total"))

K = tuple(k for k in ("exact", "planted", "clu0", "clu", "rnd0", "rnd", "anti0", "anti", "lp0", "lp")
          if any(key[2] == k for key in A))
for sigma in sorted({k[0] for k in SIM}):
    print(f"\n== sigma {sigma}: A (means over seeds; kept = share of planted groups inside one stratum; found = share "
          f"that are groups of the design; in / out = cost over the exact design's)")
    print(f"{'s':>5} {'sim':>5} {'n':>3} | " + " | ".join(f"{k:>18}" for k in K))
    for s in sorted({k[1] for k in SIM if k[0] == sigma}):
        cells = []
        for k in K:
            x = np.array(A[(sigma, s, k)])
            kp = "" if np.isnan(x[:, 0]).all() else f"k{x[:, 0].mean():.2f} "
            cells.append(f"{kp}f{x[:, 1].mean():.2f} {x[:, 2].mean():.2f}/{x[:, 3].mean():.2f}".rjust(18))
        print(f"{s:5.2f} {np.mean(SIM[(sigma, s)]):5.2f} {len(SIM[(sigma, s)]):3d} | " + " | ".join(cells))
    for est in ("ri", "adid"):
        print(f"\n-- sigma {sigma}: C, {est}: RMSE over planted's (mean of ratios), coverage, size, power at deltas")
        print(f"{'s':>5} | " + " | ".join(f"{k:>24}" for k in K))
        for s in sorted({k[1] for k in SIM if k[0] == sigma}):
            cells = []
            for k in K:
                x = np.array(C[(sigma, s, k, est)])
                pw = "/".join(f"{v:.2f}" for v in x[:, 5:].mean(axis=0))
                cells.append(f"{x[:, 1].mean():.2f} c{x[:, 3].mean():.2f} {x[:, 4].mean():.2f} {pw}".rjust(24))
            print(f"{s:5.2f} | " + " | ".join(cells))
    print(f"\n-- sigma {sigma}: seconds, mean (exact / clu / rnd / anti / lp)")
    for s in sorted({k[1] for k in TT if k[0] == sigma}):
        x = np.array(TT[(sigma, s)]); print(f"{s:5.2f}  " + " / ".join(f"{v:.1f}" for v in x.mean(axis=0)))
