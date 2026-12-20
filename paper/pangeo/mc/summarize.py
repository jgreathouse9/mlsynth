"""Summaries of the Monte Carlo for the paper: python3 -I summarize.py <mc.jsonl> <outdir> <tag>; writes LaTeX tables."""
import sys, json, collections, math
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]
out, tag = sys.argv[2], sys.argv[3]
DES = ["random", "totals_q1", "totals_q2", "pangeo_q1", "pangeo_q2"]
LAB = {"random": "Random pairs", "totals_q1": "Totals, $Q=1$", "totals_q2": "Totals, $Q=2$",
       "pangeo_q1": "Trajectory, $Q=1$", "pangeo_q2": "Trajectory, $Q=2$"}
DGPS = [d for d in ["ar1", "rw", "season", "mult"] if any(r["dgp"] == d for r in rows)]
DLAB = {"ar1": "Stationary factors", "rw": "Random-walk factors", "season": "Seasonal phases", "mult": "Multiplicative"}
TAU1 = {"mult": 5.0}
by = collections.defaultdict(list)
for r in rows:
    by[(r["dgp"], r["design"])].append(r)
rmse = lambda x, t: float(np.sqrt(np.mean((np.asarray(x) - t) ** 2)))
S = {}
for (d, k), rs in by.items():
    t1 = TAU1.get(d, 1.0)
    a = lambda key, sc="alt": np.array([r[sc][key] for r in rs], float)
    s = {"n": len(rs), "K": np.mean([r["K"] for r in rs]),
         "dsd": math.sqrt(np.mean([r["design_var"] for r in rs])),
         "rm_did": rmse(a("did"), t1), "rm_adid": rmse(a("adid"), t1), "rm_tot": rmse(a("tot"), t1),
         "bias_adid": float(np.mean(a("adid")) - t1), "bias_did": float(np.mean(a("did")) - t1),
         "size_adid": float(np.mean(a("adid_p", "null") <= 0.05)), "size_did": float(np.mean(a("did_p", "null") <= 0.05)),
         "pow_adid": float(np.mean(a("adid_p") <= 0.05)), "pow_did": float(np.mean(a("did_p") <= 0.05)),
         "cov_adid": float(np.mean((a("adid_lo") <= t1) & (t1 <= a("adid_hi")))),
         "cov_did": float(np.mean((a("did_lo") <= t1) & (t1 <= a("did_hi")))),
         "cov_loo": float(np.mean((a("loo_lo") <= t1) & (t1 <= a("loo_hi")))),
         "nonint": float(np.mean(~np.array([r["alt"]["adid_int"] for r in rs], bool))),
         "solve_s": float(np.median([r["design_s"] for r in rs])), "solve_max": float(np.max([r["design_s"] for r in rs])),
         "status": collections.Counter(r["status"] for r in rs)}
    pl = [r for r in rs if r.get("plan") and "mde" in r]
    if pl:
        s["n_plan"] = len(pl)
        s["pow_at_mde"] = float(np.mean([r["mde"]["did_p"] <= 0.05 for r in pl]))
        s["pow_at_mde_adid"] = float(np.mean([r["mde"]["adid_p"] <= 0.05 for r in pl]))
        s["mde_med"] = float(np.median([r["plan"]["mde"] for r in pl]))
        s["se_plan"] = float(np.sqrt(np.mean([r["plan"]["se"] ** 2 for r in pl])))
        s["se_ratio_med"] = float(np.median([r["plan"]["se"] / math.sqrt(r["design_var"]) for r in pl if r["design_var"] > 0]))
        s["models"] = collections.Counter(r["plan"]["model"] for r in rs if r.get("plan"))
        s["inf_mde"] = sum(1 for r in rs if r.get("plan") and not math.isfinite(r["plan"]["mde"]))
    S[(d, k)] = s
json.dump({f"{d}|{k}": {kk: (dict(v) if isinstance(v, collections.Counter) else v) for kk, v in s.items()} for (d, k), s in S.items()},
          open(f"{out}/summary_{tag}.json", "w"), indent=1)
f3 = lambda x: f"{x:.3f}"
f2 = lambda x: f"{x:.2f}"
pc = lambda x: f"{100 * x:.1f}"
# Table: precision
L = ["\\begin{table}[!tbp]", "\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
     f"\\caption{{Precision of each design, {len(rows) // 5 // len(DGPS)} panels per process, $N={rows[0]['N']}$, $T_0=52$, $P=8$. "
     "Design SD is $\\sqrt{\\E\\Var(\\hat\\tau\\mid \\mathbf{Z})}$ from Eq.~\\eqref{eq-var}, exact over the coins and averaged over panels; "
     "the last three columns are root mean squared errors of the design-based DiD, the augmented DiD and the totals ratio estimator. "
     "Ratio is the design SD over that of random pairs.}",
     f"\\label{{tab:mc-precision-{tag}}}", "\\begin{tabular}{lrrrrrr}", "\\toprule",
     "Design & Groups & Design SD & Ratio & RMSE DiD & RMSE ADiD & RMSE totals \\\\", "\\midrule"]
for d in DGPS:
    base = S[(d, "random")]["dsd"]
    L.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{DLAB[d]}}}}} \\\\")
    for i, k in enumerate(DES):
        s = S[(d, k)]
        L.append(f"\\quad {LAB[k]} & {s['K']:.1f} & {f3(s['dsd'])} & {f2(s['dsd'] / base)} & "
                 f"{f3(s['rm_did'])} & {f3(s['rm_adid'])} & {f2(s['rm_tot'])} \\\\")
    L.append("\\midrule" if d != DGPS[-1] else "\\bottomrule")
L += ["\\end{tabular}", "\\end{table}"]
open(f"{out}/tab_precision_{tag}.tex", "w").write("\n".join(L) + "\n")
# Table: inference
L = ["\\begin{table}[!tbp]", "\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
     "\\caption{Size and coverage at the 5\\% level. Size is the rejection rate of the sign-flip test with no effect; coverage "
     "is the share of intervals containing the true effect. ADiD: augmented DiD with its sign-flip interval; DiD: design-based "
     "DiD with its inverted interval; LOO: the leave-one-out $t$ interval. Non-interval: the share of panels whose ADiD accepted set is not an interval, reported as its hull.}",
     f"\\label{{tab:mc-inference-{tag}}}", "\\begin{tabular}{lrrrrrr}", "\\toprule",
     "Design & Size ADiD & Size DiD & Cover ADiD & Cover DiD & Cover LOO & Non-interval \\\\", "\\midrule"]
for d in DGPS:
    L.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{DLAB[d]}}}}} \\\\")
    for i, k in enumerate(DES):
        s = S[(d, k)]
        L.append(f"\\quad {LAB[k]} & {f3(s['size_adid'])} & {f3(s['size_did'])} & "
                 f"{f3(s['cov_adid'])} & {f3(s['cov_did'])} & {f3(s['cov_loo'])} & {f3(s['nonint'])} \\\\")
    L.append("\\midrule" if d != DGPS[-1] else "\\bottomrule")
L += ["\\end{tabular}", "\\end{table}"]
open(f"{out}/tab_inference_{tag}.tex", "w").write("\n".join(L) + "\n")
# Table: power
L = ["\\begin{table}[!tbp]", "\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
     "\\caption{Power. Columns 2--3: rejection rates of the two sign-flip tests at a fixed effect (1, or 5 under the "
     "multiplicative process). Columns 4--7: the design-time analysis of Section~\\ref{sec-power}: the median planned MDE, "
     "the ratio of the planned standard error (root mean square over panels) to the design SD of Table~\\ref{tab:mc-precision-" + tag + "}, and the rejection rate of the design-based test "
     "when the effect equals the design's own planned MDE (target 0.80), with the augmented DiD test beside it.}",
     f"\\label{{tab:mc-power-{tag}}}", "\\begin{tabular}{lrrrrrr}", "\\toprule",
     "Design & Power ADiD & Power DiD & MDE & SE ratio & At MDE, DiD & At MDE, ADiD \\\\", "\\midrule"]
for d in DGPS:
    L.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{DLAB[d]}}}}} \\\\")
    for i, k in enumerate(DES):
        s = S[(d, k)]
        if "n_plan" in s:
            tail = f"{f3(s['mde_med'])} & {f2(s['se_plan'] / s['dsd'])} & {f3(s['pow_at_mde'])} & {f3(s['pow_at_mde_adid'])}"
        else:
            tail = "-- & -- & -- & --"
        L.append(f"\\quad {LAB[k]} & {f3(s['pow_adid'])} & {f3(s['pow_did'])} & {tail} \\\\")
    L.append("\\midrule" if d != DGPS[-1] else "\\bottomrule")
L += ["\\end{tabular}", "\\end{table}"]
open(f"{out}/tab_power_{tag}.tex", "w").write("\n".join(L) + "\n")
for (d, k), s in sorted(S.items()):
    print(d, k, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in s.items()})
