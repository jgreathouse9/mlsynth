"""Section 2's figures on semi-synthetic sales: one draw against its expectation, Michigan's seven DMAs, the East
North Central region, and the region's group gaps under the totals and trajectory designs.

python3 -I figures.py <mlsynth root> <out dir> <nielsen-dma dir>

<nielsen-dma dir> holds nielsentopo.json and tv.json from https://github.com/simzou/nielsen-dma; neither is kept
here.

Public inputs: the DMA polygons (simzou/nielsen-dma, nielsentopo.json), the DMAs' Nielsen TV homes (the same
repository's tv.json, from TVB's market profiles), and the DMA names, principal states and centroids of
basedata/markets/dma_metadata.csv. Weekly sales are one draw (seed SALES_SEED) of salesgen.py's model for all 206
DMAs at once: mean weekly sales of one dollar per TV home, dynamics with salesgen.py's parameters. Each DMA's z_g is its mean weekly sales over the 104 pretest weeks, in
thousands of dollars. The individual-level row of the first figure is simulated too, and the figure says so.

Writes sales.csv (the draw, all 112 weeks), one_draw.pdf, michigan_map.pdf, region_map.pdf, region_gaps.pdf (and
.png of each) and numbers3.json."""
import itertools
import json
import sys
from pathlib import Path

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

DL = Path(sys.argv[3])
REGION = ["IL", "IN", "MI", "OH", "WI"]
SEED = 20261219

md = pd.read_csv(ROOT / "basedata/markets/dma_metadata.csv")
tv = json.load(open(DL / "tv.json"))
md["tvh"] = md.dma_code.astype(str).map(lambda c: int(tv[c]["TV Homes"]) / 1e3)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import salesgen   # noqa: E402  (beside this file)
DIVISION = {**{s: "New England" for s in ("CT", "ME", "MA", "NH", "RI", "VT")},
            **{s: "Middle Atlantic" for s in ("NJ", "NY", "PA")},
            **{s: "East North Central" for s in ("IL", "IN", "MI", "OH", "WI")},
            **{s: "West North Central" for s in ("IA", "KS", "MN", "MO", "NE", "ND", "SD")},
            **{s: "South Atlantic" for s in ("DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV")},
            **{s: "East South Central" for s in ("AL", "KY", "MS", "TN")},
            **{s: "West South Central" for s in ("AR", "LA", "OK", "TX")},
            **{s: "Mountain" for s in ("AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY")},
            **{s: "Pacific" for s in ("AK", "CA", "HI", "OR", "WA")}}
assert md.state.isin(list(DIVISION)).all(), sorted(set(md.state) - set(DIVISION))
SALES_SEED, T0, TP = 20261220, 104, 8
YW_ALL, _ = salesgen.simulate(md.tvh.to_numpy(), md.state.map(DIVISION).to_numpy(), T0 + TP, SALES_SEED)
YW = YW_ALL[:, :T0]                                     # the pretest weeks: Section 2 reads nothing else
md["tv"] = YW.mean(axis=1)                              # mean weekly sales, thousands of dollars
md["row"] = np.arange(len(md))                          # each DMA's row of YW


def subset(states):
    return md[md.state.isin(states)].sort_values("tv", ascending=False).reset_index(drop=True)


mi, reg, us = subset(["MI"]), subset(REGION), md.sort_values("tv", ascending=False).reset_index(drop=True)
num = {}

# ---- 0. the draw, every week, one row a DMA and week (sales in thousands of dollars) ------------------------------
pd.DataFrame({"dma_code": np.repeat(md.dma_code.to_numpy(), T0 + TP), "dma_name": np.repeat(md.dma_name.to_numpy(), T0 + TP),
              "state": np.repeat(md.state.to_numpy(), T0 + TP), "tv_homes_thousands": np.repeat(md.tvh.to_numpy(), T0 + TP),
              "week": np.tile(np.arange(T0 + TP), len(md)), "pretest": np.tile(np.arange(T0 + TP) < T0, len(md)),
              "sales": YW_ALL.ravel()}).to_csv(OUT / "sales.csv", index=False, float_format="%.6f")

# ---- 1. one draw against its expectation -------------------------------------------------------------------------
# the difference between the arms' mean sizes, as a share of the overall mean, under complete randomization; its
# standard deviation is CV * sqrt(1/n_t + 1/n_c) exactly (the finite-population variance of a difference in means
# with no effect, Imbens and Rubin 2015, Theorem 6.2), the CV taken with the n - 1 divisor
rng = np.random.default_rng(SEED)


def rel_diff(z, idx_t, idx_c):
    return 100.0 * (z[idx_t].mean() - z[idx_c].mean()) / z.mean()


rows = []
for label, frame, nt in (("United States, %d DMAs,\n%d paused, simulated sales" % (len(us), len(us) // 2), us,
                          len(us) // 2),
                         ("East North Central, 34 DMAs,\n17 paused, simulated sales", reg, 17),
                         ("Michigan, 7 DMAs, 3 paused,\nsimulated sales", mi, 3)):
    z = frame.tv.to_numpy()
    n = len(z)
    if n <= 12:          # every assignment, each once
        vals = [rel_diff(z, list(t), [i for i in range(n) if i not in t]) for t in itertools.combinations(range(n), nt)]
        how = "all %d assignments" % len(vals)
    else:
        vals = []
        for _ in range(400):
            p = rng.permutation(n)
            vals.append(rel_diff(z, p[:nt], p[nt:]))
        how = "400 draws"
    cv = z.std(ddof=1) / z.mean()
    rows.append(dict(label=label, n=n, nt=nt, vals=vals, how=how, cv=cv,
                     sd_exact=100.0 * cv * np.sqrt(1 / nt + 1 / (n - nt))))

# 14 million simulated individuals: pre-period spend lognormal with coefficient of variation 3; 2 million held out,
# 10 million at business as usual, 2 million exposed once; the held-out arm against business as usual
CV_IND = 3.0
s2 = np.log(1 + CV_IND ** 2)
pop = rng.lognormal(mean=-s2 / 2, sigma=np.sqrt(s2), size=14_000_000)
ind = []
for _ in range(100):
    p = rng.permutation(pop.size)
    hold, bau = pop[p[:2_000_000]], pop[p[4_000_000:]]
    ind.append(100.0 * (hold.mean() - bau.mean()) / pop.mean())
cv_ind = float(pop.std(ddof=1) / pop.mean())
rows.insert(0, dict(label="14 million individuals (simulated),\n2 million held out", n=14_000_000, nt=2_000_000,
                    vals=ind, how="100 draws", cv=cv_ind,
                    sd_exact=100.0 * cv_ind * np.sqrt(1 / 2e6 + 1 / 1e7)))
num["one_draw"] = [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items() if k != "vals"}
                   | dict(sd_draws=float(np.std(r["vals"], ddof=1)), lo=float(np.min(r["vals"])),
                          hi=float(np.max(r["vals"]))) for r in rows]

# ---- 2. Michigan ---------------------------------------------------------------------------------------------------
zm = mi.tv.to_numpy()
mname = mi.dma_name.tolist()
S = zm.sum()
# strata of two consecutive DMAs by size, the smallest joining the last (one paused in each stratum)
strata_m = [[0, 1], [2, 3], [4, 5, 6]]
share_s = sorted(100 * zm[list(c)].sum() / S for c in itertools.product(*strata_m))
share_c = sorted(100 * zm[list(t)].sum() / S for t in itertools.combinations(range(7), 3))

from mlsynth import PANGEO   # noqa: E402

df = pd.DataFrame({"dma": mname, "t": 0, "y": zm, "arm": "A"})
res = PANGEO(dict(df=df, outcome="y", arm="arm", unitid="dma", time="t", max_supergeo_size=6,
                  objective="supergeo_total")).fit()
mi_pairs = [(list(p.treatment), list(p.control)) for p in res.arm_designs["A"].pairs]
rep = res.mip_reports["A"]
assert len(mi_pairs) == 1 and sorted(mi_pairs[0][0] + mi_pairs[0][1]) == sorted(mname), mi_pairs
best3 = zm[1:4].sum()
num["michigan"] = dict(
    names=mname, tv=zm.tolist(), total=float(S), detroit_share=float(100 * zm[0] / S), others=float(zm[1:].sum()),
    detroit_minus_others=float(zm[0] - zm[1:].sum()), best_three=float(best3),
    strata=[[mname[i] for i in h] for h in strata_m], strata_share_range=[share_s[0], share_s[-1]],
    strata_assignments=len(share_s), complete_share_range=[share_c[0], share_c[-1]],
    complete_assignments=len(share_c), pangeo=dict(pairs=mi_pairs, status=rep.status, gap=rep.proven_gap,
                                                    seconds=rep.solve_seconds, objective=rep.objective_value))

# one draw of the strata design (a fair choice of the paused DMA in each stratum)
paused_s = np.zeros(7, bool)
for h in strata_m:
    paused_s[rng.choice(h)] = True
group_ms = np.empty(7, int)
for k, h in enumerate(strata_m):
    group_ms[h] = k + 1
paused_g = np.zeros(7, bool)
coin = rng.integers(2)
side = [mname.index(u) for u in (mi_pairs[0][0] if coin == 0 else mi_pairs[0][1])]
paused_g[side] = True
num["michigan"]["draw"] = dict(strata_paused=[mname[i] for i in np.flatnonzero(paused_s)],
                               strata_paused_share=float(100 * zm[paused_s].sum() / S),
                               supergeo_paused=[mname[i] for i in np.flatnonzero(paused_g)],
                               supergeo_paused_share=float(100 * zm[paused_g].sum() / S))

# ---- 3. the region: complete randomization, strata of four, PANGEO at Q = 2 -----------------------------------------
z = reg.tv.to_numpy()
name = reg.dma_name.tolist()
N = len(z)
pos = {n: i for i, n in enumerate(name)}
strata = [list(range(i, min(i + 4, N))) for i in range(0, N, 4)]
res2 = PANGEO(dict(df=pd.DataFrame({"dma": name, "t": 0, "y": z, "arm": "A"}), outcome="y", arm="arm", unitid="dma",
                   time="t", max_supergeo_size=2, objective="supergeo_total")).fit()
design = [([pos[u] for u in p.treatment], [pos[u] for u in p.control]) for p in res2.arm_designs["A"].pairs]
r2 = res2.mip_reports["A"]
var = dict(complete=N * z.var(ddof=1), stratified4=float(sum(len(h) * z[h].var(ddof=1) for h in strata)),
           supergeo2=float(sum((z[t].sum() - z[c].sum()) ** 2 for t, c in design)))
assert abs(var["supergeo2"] - r2.objective_value) <= 1e-9 * var["supergeo2"]

rng_r = np.random.default_rng(SEED)
paused_c = np.zeros(N, bool)
paused_c[rng_r.permutation(N)[:N // 2]] = True
paused_r = np.zeros(N, bool)
for h in strata:
    paused_r[rng_r.choice(h, len(h) // 2, replace=False)] = True
group_r = np.empty(N, int)
for k, h in enumerate(strata):
    group_r[h] = k + 1
order = sorted(range(len(design)), key=lambda k: -(z[design[k][0]].sum() + z[design[k][1]].sum()))
paused_p = np.zeros(N, bool)
group_p = np.empty(N, int)
for rank, k in enumerate(order):
    t, c = design[k]
    flip = rng_r.integers(2)
    paused_p[t if flip == 0 else c] = True
    group_p[t + c] = rank + 1
num["region"] = dict(
    N=N, sd={k: float(np.sqrt(v)) for k, v in var.items()}, groups=len(design), assignments=2 ** len(design),
    status=r2.status, seconds=r2.solve_seconds,
    complete_draw=dict(paused=float(z[paused_c].sum()), unpaused=float(z[~paused_c].sum()),
                       chicago_paused=bool(paused_c[0])),
    detroit_group=[([name[i] for i in t], [name[i] for i in c]) for t, c in design if pos["Detroit, MI"] in t + c])
OUT.mkdir(parents=True, exist_ok=True)
# the region's weekly panel, and the trajectory design at Q = 2 on it (PANGEO's default objective and window)
Yr = YW[reg.row.to_numpy()]
long = pd.DataFrame({"dma": np.repeat(name, T0), "t": np.tile(np.arange(T0), N), "y": Yr.ravel(), "arm": "A"})
res3 = PANGEO(dict(df=long, outcome="y", arm="arm", unitid="dma", time="t", max_supergeo_size=2)).fit()
design_tr = [([pos[u] for u in p.treatment], [pos[u] for u in p.control]) for p in res3.arm_designs["A"].pairs]
r3 = res3.mip_reports["A"]


def gaps(dz):
    """Each group's gap, log of one half's weekly sales less the other's, centred on its pretest mean, in %."""
    g = np.array([np.log(Yr[t].sum(axis=0)) - np.log(Yr[c].sum(axis=0)) for t, c in dz])
    return 100.0 * (g - g.mean(axis=1, keepdims=True))


g_tot, g_tr = gaps(design), gaps(design_tr)
chi = pos["Chicago, IL"]
num["region"]["trajectory"] = dict(
    groups=len(design_tr), status=r3.status, seconds=r3.solve_seconds,
    rms_totals=float(np.sqrt((g_tot ** 2).mean())), rms_trajectory=float(np.sqrt((g_tr ** 2).mean())),
    rms_by_group_totals=np.sqrt((g_tot ** 2).mean(axis=1)).tolist(),
    rms_by_group_trajectory=np.sqrt((g_tr ** 2).mean(axis=1)).tolist(),
    sd_totals_of_trajectory_design=float(np.sqrt(sum((z[t].sum() - z[c].sum()) ** 2 for t, c in design_tr))),
    chicago_group_trajectory=[([name[i] for i in t], [name[i] for i in c]) for t, c in design_tr if chi in t + c],
    pairs_trajectory=[([name[i] for i in t], [name[i] for i in c]) for t, c in design_tr])
num["region"]["chicago_group_totals"] = [([name[i] for i in t], [name[i] for i in c]) for t, c in design if chi in t + c]
num["sales"] = dict(seed=SALES_SEED, weeks=T0, us_total=float(us.tv.sum()), region_total=float(z.sum()),
                    michigan_total=float(zm.sum()), chicago=float(z[chi]), detroit=float(z[pos["Detroit, MI"]]),
                    median_us=float(np.median(us.tv)), corr_tv=float(np.corrcoef(md.tv, md.tvh)[0, 1]),
                    ratio_to_tv=dict(zip(reg.dma_name, (reg.tv / reg.tvh).round(4).tolist())))
json.dump(num, open(OUT / "numbers3.json", "w"), indent=1)

# ---- drawing -------------------------------------------------------------------------------------------------------
import matplotlib                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.patheffects as pe                     # noqa: E402
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.collections import PolyCollection       # noqa: E402
from matplotlib.lines import Line2D                     # noqa: E402
from matplotlib.patches import Patch                    # noqa: E402

INK, INK2, CONTEXT, EDGE, GRID = "#191919", "#666666", "#ececec", "#ffffff", "#e6e6e6"
PAUSED, ON = "#257de0", "#f47230"   # categorical slots 1-2 of the reference palette, validated all-pairs
plt.rcParams.update({"font.family": "serif", "font.size": 8})


def tidy(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(axis="x", labelsize=7, colors=INK2, length=2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


# figure 1: one draw against its expectation
fig, ax = plt.subplots(figsize=(6.6, 2.7))
fig.subplots_adjust(left=0.30, right=0.88, top=0.97, bottom=0.18)
jit = np.random.default_rng(1)
for i, r in enumerate(rows):
    v = np.asarray(r["vals"])
    ax.scatter(v, i + jit.uniform(-0.18, 0.18, v.size), s=7, color=PAUSED, alpha=0.45, edgecolors="none")
    sd = r["sd_exact"]
    ax.text(1.02, i, ("SD %.2f%%" % sd) if sd < 1 else ("SD %.0f%%" % sd), transform=ax.get_yaxis_transform(),
            va="center", ha="left", fontsize=7.5, color=INK)
ax.axvline(0, color=INK2, lw=0.6, zorder=0)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r["label"] for r in rows], fontsize=7.5, color=INK, linespacing=1.15)
ax.set_ylim(len(rows) - 0.5, -0.5)
ax.set_xlabel("Paused arm's mean minus the other arm's, % of the overall mean", fontsize=7.5, color=INK)
tidy(ax)
fig.savefig(OUT / "one_draw.pdf")
fig.savefig(OUT / "one_draw.png", dpi=200)
plt.close(fig)

# maps
topo = json.load(open(DL / "nielsentopo.json"))
sx, sy = topo["transform"]["scale"]
tx, ty = topo["transform"]["translate"]
arcs = []
for a in topo["arcs"]:
    q = np.cumsum(np.asarray(a, float), axis=0)
    arcs.append(np.column_stack([q[:, 0] * sx + tx, q[:, 1] * sy + ty]))


def ring(ix):
    pts = []
    for i in ix:
        a = arcs[i] if i >= 0 else arcs[~i][::-1]
        pts.append(a if not pts else a[1:])
    return np.vstack(pts)


def rings(g):
    if g["type"] == "Polygon":
        return [ring(r) for r in g["arcs"]]
    return [ring(r) for poly in g["arcs"] for r in poly]


LAT1, LAT2, LAT0, LON0 = np.radians([29.5, 45.5, 37.5, -86.0])
NN = (np.sin(LAT1) + np.sin(LAT2)) / 2
CC = np.cos(LAT1) ** 2 + 2 * NN * np.sin(LAT1)
RHO0 = np.sqrt(CC - 2 * NN * np.sin(LAT0)) / NN


def albers(lon, lat):
    """Albers equal-area conic, standard parallels 29.5 and 45.5 degrees north (USGS), central meridian 86 west."""
    lam, phi = np.radians(lon), np.radians(lat)
    rho = np.sqrt(CC - 2 * NN * np.sin(phi)) / NN
    th = NN * (lam - LON0)
    return rho * np.sin(th), RHO0 - rho * np.cos(th)


shapes = {int(g["id"]): [np.column_stack(albers(r[:, 0], r[:, 1])) for r in rings(g)]
          for g in topo["objects"]["nielsen_dma"]["geometries"]}
code_of = dict(zip(md.dma_name, md.dma_code))


def draw_map(ax, frame, paused, labels, title, nudge=None):
    own = {int(code_of[n]): i for i, n in enumerate(frame.dma_name)}
    ctx, mine, col = [], [], []
    for code, polys in shapes.items():
        if code in own:
            mine += polys
            col += [PAUSED if paused[own[code]] else ON] * len(polys)
        else:
            ctx += polys
    xy = np.vstack([p for c in own for p in shapes[c]])
    (x0, y0), (x1, y1) = xy.min(0), xy.max(0)
    mx, my = 0.04 * (x1 - x0), 0.04 * (y1 - y0)
    ax.add_collection(PolyCollection(ctx, facecolors=CONTEXT, edgecolors=EDGE, linewidths=0.4))
    ax.add_collection(PolyCollection(mine, facecolors=col, edgecolors=EDGE, linewidths=0.5))
    for code, i in own.items():
        if labels[i] == "":
            continue
        lx, ly = albers(frame.longitude[i], frame.latitude[i])
        if nudge and frame.dma_name[i] in nudge:
            lx, ly = lx + nudge[frame.dma_name[i]][0] * (x1 - x0), ly + nudge[frame.dma_name[i]][1] * (y1 - y0)
        ax.text(lx, ly, labels[i], ha="center", va="center", fontsize=6.5, color=INK,
                path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    ax.set_xlim(x0 - mx, x1 + mx)
    ax.set_ylim(y0 - my, y1 + my)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")


def draw_rows(dax, zz, paused, group, word, xmax, names=None):
    K = group.max()
    for k in range(1, K + 1):
        tt, cc = zz[paused & (group == k)].sum(), zz[~paused & (group == k)].sum()
        dax.plot([tt, cc], [k, k], color="#bdbdbd", lw=1.2, zorder=1, solid_capstyle="round")
        dax.scatter([cc], [k], s=46, facecolors="white", edgecolors=ON, linewidths=1.4, zorder=2)
        dax.scatter([tt], [k], s=14, color=PAUSED, zorder=3, edgecolors="none")
    dax.set_ylim(K + 0.7, 0.3)
    dax.set_yticks(range(1, K + 1))
    dax.set_yticklabels(names if names else [str(k) for k in range(1, K + 1)], fontsize=6.5, color=INK2)
    dax.set_xlim(0, xmax)
    tidy(dax)
    dax.set_xlabel("Weekly sales on each side, $ thousands (simulated)", fontsize=7.5, color=INK)
    dax.set_ylabel(word, fontsize=7.5, color=INK)


def legend(fig, y=0.0):
    fig.legend(handles=[Patch(facecolor=PAUSED, label="ads paused"), Patch(facecolor=ON, label="ads on"),
                        Line2D([], [], ls="none", marker="o", ms=3.8, color=PAUSED, label="paused side's total"),
                        Line2D([], [], ls="none", marker="o", ms=6.5, mfc="white", mec=ON, mew=1.4,
                               label="unpaused side's total")],
               loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, y))


# figure 2: Michigan
short = {n: n.split(",")[0].split("-")[0] for n in mname}
lab = ["%s\n%s" % (short[n], f"{v:,.0f}") for n, v in zip(mname, zm)]
fig = plt.figure(figsize=(6.6, 5.0))
gs = fig.add_gridspec(2, 2, height_ratios=[3.6, 1.0], hspace=0.12, wspace=0.08,
                      left=0.11, right=0.99, top=0.95, bottom=0.15)
axm = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
axd = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
group_mg = np.ones(7, int)
xm = 1.05 * S
draw_map(axm[0], mi, paused_s, lab, "(a) Strata of two by size")
draw_map(axm[1], mi, paused_g, lab, "(b) Detroit against the rest")
draw_rows(axd[0], zm, paused_s, group_ms, "stratum", xm)
draw_rows(axd[1], zm, paused_g, group_mg, "pair", xm)
legend(fig)
fig.savefig(OUT / "michigan_map.pdf")
fig.savefig(OUT / "michigan_map.png", dpi=200)
plt.close(fig)

# figure 3: the region
fig = plt.figure(figsize=(7.0, 5.4))
gs = fig.add_gridspec(2, 3, height_ratios=[2.6, 1.9], hspace=0.08, wspace=0.2,
                      left=0.06, right=0.99, top=0.95, bottom=0.13)
axm = [fig.add_subplot(gs[0, j]) for j in range(3)]
axd = [fig.add_subplot(gs[1, j]) for j in range(3)]
group_c = np.ones(N, int)
draw_map(axm[0], reg, paused_c, [""] * N, "(a) Complete randomization")
draw_map(axm[1], reg, paused_r, [str(g) for g in group_r], "(b) Strata of four by size")
draw_map(axm[2], reg, paused_p, [str(g) for g in group_p], "(c) PANGEO supergeo pairs")
draw_rows(axd[0], z, paused_c, group_c, "", 1.05 * max(z[paused_c].sum(), z[~paused_c].sum()), names=["all"])
xr = 1.05 * max(max(z[p & (g == k)].sum(), z[~p & (g == k)].sum())
                for p, g in ((paused_r, group_r), (paused_p, group_p)) for k in range(1, g.max() + 1))
draw_rows(axd[1], z, paused_r, group_r, "stratum", xr)
draw_rows(axd[2], z, paused_p, group_p, "pair", xr)
axd[0].set_xlabel(""); axd[2].set_xlabel("")
legend(fig)
fig.savefig(OUT / "region_map.pdf")
fig.savefig(OUT / "region_map.png", dpi=200)
plt.close(fig)
# figure 4: the region's group gaps, totals design against trajectory design
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.17, wspace=0.08)
lim = 1.05 * max(np.abs(g_tot).max(), np.abs(g_tr).max())
for ax, g, dz, title in ((axs[0], g_tot, design, "(a) Totals design"), (axs[1], g_tr, design_tr, "(b) Trajectory design")):
    for k, (t, c) in enumerate(dz):
        mine = chi in t + c
        ax.plot(np.arange(T0), g[k], color=PAUSED if mine else "#9a9a9a", lw=1.3 if mine else 0.6,
                alpha=1.0 if mine else 0.8, zorder=3 if mine else 2)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_ylim(-lim, lim)
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.set_xlabel("Pretest week", fontsize=7.5, color=INK)
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    for sp_ in ("left", "bottom"):
        ax.spines[sp_].set_color(INK2); ax.spines[sp_].set_linewidth(0.6)
    ax.tick_params(labelsize=7, colors=INK2, length=2)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    k0 = [k for k, (t, c) in enumerate(dz) if chi in t + c][0]
    ax.plot([T0 - 38, T0 - 31], [lim * 0.88, lim * 0.88], color=PAUSED, lw=1.3)
    ax.text(T0 - 29, lim * 0.88, "Chicago's group", color=INK, fontsize=7, ha="left", va="center")
axs[0].set_ylabel("Gap between halves, % (simulated)", fontsize=7.5, color=INK)
fig.savefig(OUT / "region_gaps.pdf")
fig.savefig(OUT / "region_gaps.png", dpi=200)
plt.close(fig)
print(json.dumps({k: num[k] for k in ("one_draw", "michigan")}, indent=1, default=str)[:6000])
print(json.dumps(num["region"], indent=1))
