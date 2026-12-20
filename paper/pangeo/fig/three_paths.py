"""Figure: equal totals for different reasons. Constructed paths, no noise."""
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

T0, P = 52, 8
t = np.arange(1, T0 + P + 1)
s = np.sin(2 * np.pi * t / 52)
paths = {"a": 100 + 10 * s, "b": 100 - 10 * s, "c": 50 + 10 * s}
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f3f3f3"
COL = {"a": "#257de0", "b": "#f47230", "c": "#00b894"}   # slots 1-3, validated all-pairs

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6})
fig, ax = plt.subplots(2, 2, figsize=(6.5, 4.3), sharex=True,
                       gridspec_kw={"height_ratios": [1.6, 1.0], "hspace": 0.12, "wspace": 0.28})
pre = t <= T0

def frame(a):
    a.axvspan(T0 + 0.5, T0 + P + 0.5, color=BAND, lw=0, zorder=0)
    a.grid(axis="y", color=GRID, lw=0.5)
    a.set_axisbelow(True)
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
    a.set_xlim(1, T0 + P)

stats = {}
for j, (h, l) in enumerate((("a", "b"), ("a", "c"))):
    top, bot = ax[0, j], ax[1, j]
    frame(top); frame(bot)
    for g in (h, l):
        top.plot(t, paths[g], color=COL[g], lw=1.4, solid_capstyle="round")
    gap = paths[h] - paths[l]
    m = gap[pre].mean()
    ssr = ((gap[pre] - m) ** 2).sum()
    ctot = (paths[h][pre].sum() - paths[l][pre].sum()) ** 2
    delta = gap[~pre].mean() - m
    stats[h + l] = (ssr, ctot, delta)
    bot.plot(t, gap, color=INK, lw=1.2)
    bot.hlines(m, 1, T0, color=INK2, lw=0.8)
    top.set_ylim(30, 120)
    top.set_yticks([40, 60, 80, 100, 120])
    top.text(T0 + P / 2 + 0.5, 32, "test", ha="center", va="bottom", color=INK2, fontsize=8)
    bot.set_xlabel("week")
    bot.set_xticks([1, 13, 26, 39, 52, 60])
    bot.text(0.02, 0.95, r"$\gamma_t = Z_{%s,t} - Z_{%s,t}$" % (h, l), transform=bot.transAxes,
             va="top", ha="left", color=INK, fontsize=9)
    bot.text(0.98, 0.05, r"$C^{\mathrm{tot}} = %s$,  $\mathrm{SSR} = %s$,  $\Delta = %.1f$"
             % (f"{ctot:,.0f}".replace(",", r"{,}"), f"{ssr:,.0f}".replace(",", r"{,}"), delta),
             transform=bot.transAxes, va="bottom", ha="right", color=INK, fontsize=8,
             bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
ax[1, 0].set_ylim(-40, 44); ax[1, 0].set_yticks([-20, 0, 20])
ax[1, 1].set_ylim(8, 92); ax[1, 1].set_yticks([30, 50, 70])
ax[0, 0].set_ylabel(r"$Z_{gt}$"); ax[1, 0].set_ylabel("gap")
ax[0, 0].set_title("Equal totals, crossing paths", fontsize=9, color=INK, loc="left")
ax[0, 1].set_title("Unequal totals, parallel paths", fontsize=9, color=INK, loc="left")
# direct labels, where the two lines of each panel are apart
ax[0, 0].text(13, 111.5, "geo $a$", ha="center", va="bottom", color=INK)
ax[0, 0].text(13, 88.5, "geo $b$", ha="center", va="top", color=INK)
ax[0, 1].text(13, 111.5, "geo $a$", ha="center", va="bottom", color=INK)
ax[0, 1].text(13, 61.5, "geo $c$", ha="center", va="bottom", color=INK)
for a in ax.flat:
    a.tick_params(labelsize=8, length=2.5)
fig.savefig("three_paths.pdf", bbox_inches="tight")
fig.savefig("three_paths.png", bbox_inches="tight", dpi=110)
for k, v in stats.items():
    print(k, "SSR %.1f Ctot %.1f Delta %.3f" % v)
