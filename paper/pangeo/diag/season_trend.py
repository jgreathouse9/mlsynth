"""Seasonal process with each geo's trend scaled by k (1 = the study's process, 0 = no trends): is the augmented
estimate's advantage on the trajectory designs the trend term?  python3 -I season_trend.py <root> <k> <nrep> <out>"""
import sys, json, zlib, numpy as np
from pathlib import Path
root, k, nrep, out = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
src = open(Path(__file__).resolve().parents[1] / "mc" / "mc.py").read().split("DESIGNS = (")[0]
old = "tr[:, None] * t + eps"
assert src.count(old) == 1
src = src.replace(old, f"{k!r} * tr[:, None] * t + eps")
sys.argv = ["mc.py", root, "season", "0", "1", "/dev/null", "50"]
g = {"__name__": "mcdiag"}; exec(src, g)
with open(out, "a") as fh:
    for rep in range(nrep):
        rng = np.random.default_rng([20261219, zlib.crc32(b"season"), rep]); Y = g["panel"](rng)
        for name, q in (("random", None), ("pangeo_q1", 1), ("pangeo_q2", 2)):
            groups, status, plan = g["random_pairs"](rng) if q is None else g["pangeo_groups"](Y, q, "ss_res")
            r = g["score"](groups, Y, rng, None)
            fh.write(json.dumps({"k": k, "rep": rep, "design": name, "status": status, "dv": r["design_var"],
                                 "adid": r["null"]["adid"], "did": r["null"]["did"]}) + "\n"); fh.flush()
