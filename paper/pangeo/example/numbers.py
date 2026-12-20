"""Further Section 2 numbers on the same sales draw as figures.py (matched pairs, variance shares, Q = 3 design).

python3 -I numbers.py <mlsynth root> <out.json> <nielsen-dma dir>"""
import json, sys
from pathlib import Path
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
src = open(Path(__file__).resolve().parent / "figures.py").read()
head = src[:src.index("# ---- 1. one draw against its expectation")]
exec(compile(head, "figures-head", "exec"))
from mlsynth import PANGEO
z = reg.tv.to_numpy(); name = reg.dma_name.tolist(); N = len(z); pos = {n: i for i, n in enumerate(name)}
out = {}
strata = [list(range(i, min(i + 4, N))) for i in range(0, N, 4)]
vs = [len(h) * z[h].var(ddof=1) for h in strata]
out["strata4_first_share"] = vs[0] / sum(vs)
pairs = [[i, i + 1] for i in range(0, N, 2)]
vp = [(z[a] - z[b]) ** 2 for a, b in pairs]
out["pairs_sd"] = float(np.sqrt(sum(vp))); out["pairs_first_share"] = vp[0] / sum(vp)
out["complete_sd"] = float(np.sqrt(N * z.var(ddof=1)))
def tot(Q):
    r = PANGEO(dict(df=pd.DataFrame({"dma": name, "t": 0, "y": z, "arm": "A"}), outcome="y", arm="arm", unitid="dma",
                    time="t", max_supergeo_size=Q, objective="supergeo_total")).fit()
    d = [([pos[u] for u in p.treatment], [pos[u] for u in p.control]) for p in r.arm_designs["A"].pairs]
    rep = r.mip_reports.get("A")
    diffs = [abs(z[t].sum() - z[c].sum()) for t, c in d]
    return d, rep, diffs
for Q in (1, 2, 3):
    d, rep, diffs = tot(Q)
    v = np.array(diffs) ** 2
    chi = [k for k, (t, c) in enumerate(d) if pos["Chicago, IL"] in t + c][0]
    out[f"Q{Q}"] = dict(sd=float(np.sqrt(v.sum())), status=None if rep is None else rep.status,
                        seconds=None if rep is None else rep.solve_seconds, groups=len(d),
                        chicago_group=[[name[i] for i in d[chi][0]], [name[i] for i in d[chi][1]]],
                        chicago_sides=[float(z[d[chi][0]].sum()), float(z[d[chi][1]].sum())],
                        chicago_share=float(v[chi] / v.sum()),
                        max_other_diff=float(max(x for k, x in enumerate(diffs) if k != chi)),
                        total_abs_diff=float(sum(diffs)),
                        best_other_group=None)
    if Q == 3:
        k = int(np.argmin([x if k != chi else np.inf for k, x in enumerate(diffs)]))
        out["Q3"]["chicago_diff"] = float(diffs[chi])
        out["Q3"]["groups_list"] = [[[name[i] for i in t], [name[i] for i in c], float(diffs[j])] for j, (t, c) in enumerate(d)]
out["ratio_pairs_to_Q2"] = out["pairs_sd"] / out["Q2"]["sd"]
out["ratio_Q1opt_to_Q2"] = out["Q1"]["sd"] / out["Q2"]["sd"]
zm = mi.tv.to_numpy(); S = zm.sum()
import itertools
sh = sorted(100 * zm[list(c)].sum() / S for c in itertools.product([0, 1], [2, 3], [4, 5, 6]))
out["michigan_closest_to_half"] = float(min(abs(x - 50) for x in sh))
out["michigan_first_stratum_gap"] = float(zm[0] - zm[1]); out["michigan_first_stratum_gap_share"] = float(100 * (zm[0] - zm[1]) / S)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "Q3"}, indent=1)); print(json.dumps({k: v for k, v in out["Q3"].items() if k != "groups_list"}, indent=1))
for g in out["Q3"]["groups_list"]: print(g)
