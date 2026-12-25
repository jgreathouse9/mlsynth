"""Known-truth study of a distance term between a group's halves (roadmap phase 9, item 2).

The term. With ``Gamma_ij = (d_ij / s_d)^alpha`` for the straight-line distance ``d_ij`` between two markets and
``s_d`` the root mean square distance of the panel's markets from their centre, the energy distance of halves ``A``
and ``B``,

    E_alpha(A, B) = mean_{A x B} Gamma - mean_{A x A} Gamma / 2 - mean_{B x B} Gamma / 2,

is the variance a shock with ``Var(f_i - f_j) = Gamma_ij`` adds to the gap between the halves' means. It enters
PANGEO as covariates: the columns ``Phi`` with ``||Phi_i - Phi_j||^2 = Gamma_ij`` (classical scaling of ``Gamma``,
:func:`embed`), unstandardized, each at the weight ``w``. At ``alpha = 2`` the columns are the markets' points on
the unit sphere over ``s_d`` and the term is the squared distance between the halves' mean points, the form
``distance_weight`` builds (``mlsynth/utils/pangeo_helpers/distance.py``).

Markets: ``N`` media markets drawn from ``basedata/markets/dma_metadata.csv`` (Alaska and Hawaii left out). Truth,
with nothing treated:

    y_it = 100 + N(0, 5^2)_i + lam_i f_t + gamma_t W_it + e_it,

``f`` an AR(1) factor (0.8), ``lam_i ~ N(1, 0.5^2)`` with no spatial structure, ``e`` standard normal and ``W_it``
the market's observed weekly temperature anomaly (week-of-year mean removed, pooled sd 1), a real spatial field.
``gamma_t`` is ``g_pre`` in the design window and ``g_post`` in the 8 test weeks (:data:`WORLDS`). The statistic is
the mean over groups of the change in the halves' gap from the window to the test, signed by fair coins, so a
design's A/A variance is ``(1 / K^2) sum_p Delta_p^2`` exactly (:func:`aa_variance`). Each design's root mean
square A/A error over the draws is reported over the plain design's, with the mean distance between halves in km.
The weight is ``k`` times the plain design's mean group cost.

Run (``ROOT`` the repository, single-threaded; rows are appended to ``OUT``)::

    python distance_term.py run ROOT OUT N Q REPS
    python distance_term.py show OUT [OUT ...]
    python distance_term.py variogram ROOT
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from mlsynth.utils.pangeo_helpers import distance as _distance
from mlsynth.utils.pangeo_helpers.pipeline import run_pangeo
from mlsynth.utils.pangeo_helpers.setup import prepare_pangeo_inputs

T_POST = 8
WORLDS = {"A none": (52, 0.0, 0.0), "B stationary": (52, 1.0, 1.0), "C new shock": (52, 0.0, 1.0),
          "D short pre": (12, 1.0, 1.0), "E stronger": (52, 1.0, 2.0)}     # window weeks, g_pre, g_post
KS = (0.03, 0.1, 0.3, 1.0, 3.0)
ALPHAS = (2.0, 1.0, 0.5)


def anomalies(root, column):
    """A weekly weather series with each market's week-of-year mean removed: weeks by market code."""
    wx = pd.read_parquet(f"{root}/basedata/markets/dma_weather_weekly.parquet",
                         columns=["dma_code", "week_start", column])
    wide = wx.pivot(index="week_start", columns="dma_code", values=column).sort_index()
    woy = wide.index.isocalendar().week.to_numpy()
    return (wide - wide.groupby(woy).transform("mean")).fillna(0.0)


def load_markets(root, column="tmax_c"):
    """The continental media markets with weather: their unit-sphere points and the anomalies of ``column``, weeks
    by markets, with pooled sd 1."""
    meta = pd.read_csv(f"{root}/basedata/markets/dma_metadata.csv")
    meta = meta[~meta.state.isin(["AK", "HI"])].reset_index(drop=True)
    anom = anomalies(root, column)
    anom = anom / float(np.nanstd(anom.to_numpy()))
    codes = [c for c in meta.dma_code if c in anom.columns]
    meta = meta.set_index("dma_code").loc[codes]
    return _distance.chord_coordinates(meta.latitude.to_numpy(), meta.longitude.to_numpy()), anom[codes].to_numpy()


def embed(xyz, alpha):
    """Columns ``Phi`` with ``||Phi_i - Phi_j||^2 = (d_ij / s_d)^alpha``, by classical scaling, and the ratio of
    the smallest to the largest eigenvalue of the scaled matrix (negative when the power has no such columns)."""
    s_d = float(np.sqrt(((xyz - xyz.mean(axis=0)) ** 2).sum(axis=1).mean()))
    D = np.linalg.norm(xyz[:, None] - xyz[None], axis=2) / s_d
    n = len(xyz)
    J = np.eye(n) - 1.0 / n
    lam, V = np.linalg.eigh(-0.5 * J @ D ** alpha @ J)
    keep = lam > 1e-10 * lam.max()
    return V[:, keep] * np.sqrt(lam[keep]), float(lam.min() / lam.max())


def aa_variance(Y, pairs, t_pre):
    """The design's A/A variance over its coins: ``(1 / K^2) sum_p Delta_p^2``, ``Delta_p`` the change of the
    halves' gap from the window's mean to the test's."""
    d = []
    for a, b in pairs:
        gap = Y[a].mean(axis=0) - Y[b].mean(axis=0)
        d.append(gap[t_pre:].mean() - gap[:t_pre].mean())
    d = np.asarray(d)
    return float((d ** 2).sum() / d.size ** 2)


def mean_km(xyz, pairs):
    """The mean straight-line distance between the halves' mean points, in km."""
    return float(np.mean([_distance.EARTH_RADIUS_KM * np.linalg.norm(xyz[a].mean(0) - xyz[b].mean(0))
                          for a, b in pairs]))


def fit(df, units, q, cols=None, w=0.0):
    """PANGEO's design on ``df``, with the covariates ``cols`` at weight ``w`` each when given: the groups as
    index pairs into ``units``, and the design's trajectory cost."""
    if cols:
        inp = prepare_pangeo_inputs(df, "y", "arm", "unit", "time", covariates=cols, standardize_covariates=False)
        res = run_pangeo(inp, max_supergeo_size=q, compute_power=False, covariate_weights={c: w for c in cols})
    else:
        res = run_pangeo(prepare_pangeo_inputs(df, "y", "arm", "unit", "time"), max_supergeo_size=q,
                         compute_power=False)
    des = res.arm_designs["A"]
    pos = {u: j for j, u in enumerate(units)}
    return [([pos[u] for u in p.treatment], [pos[u] for u in p.control]) for p in des.pairs], des.total_gap_variance


def panel(rng, A, n, t_pre, g_pre, g_post):
    """One draw: the markets' indices and their outcomes, markets by ``t_pre + T_POST`` weeks."""
    idx = np.sort(rng.choice(A.shape[1], n, replace=False))
    start = int(rng.integers(0, A.shape[0] - t_pre - T_POST))
    W = A[start:start + t_pre + T_POST, idx].T
    T = t_pre + T_POST
    f = np.zeros(T)
    for t in range(1, T):
        f[t] = 0.8 * f[t - 1] + rng.normal()
    lam = rng.normal(1.0, 0.5, n)
    g = np.r_[np.full(t_pre, g_pre), np.full(T_POST, g_post)]
    return idx, (100.0 + rng.normal(0, 5, n)[:, None] + lam[:, None] * f[None, :] + g[None, :] * W
                 + rng.normal(size=(n, T)))


def run(root, out, n, q, reps, worlds=None, ks=KS, alphas=ALPHAS):
    """The study at ``n`` markets and halves of at most ``q``: a progress line every ten draws and one JSON row
    per world, power and weight, appended to ``out``."""
    XYZ, A = load_markets(root)
    if not 2 <= n <= len(XYZ):
        raise ValueError(f"{n} markets asked for; the panel holds {len(XYZ)}")
    worlds = WORLDS if worlds is None else worlds
    units = [f"m{j:03d}" for j in range(n)]
    with open(out, "a", buffering=1) as log:
        print(f"# n={n} Q={q} reps={reps}", file=log)
        for wname, (t_pre, g_pre, g_post) in worlds.items():
            acc, km, worst, t0 = {}, {}, 0.0, time.time()
            for rep in range(reps):
                rng = np.random.default_rng(1000 * rep + 7)
                idx, Y = panel(rng, A, n, t_pre, g_pre, g_post)
                xyz = XYZ[idx]
                base = pd.DataFrame({"unit": np.repeat(units, t_pre), "time": np.tile(np.arange(t_pre), n),
                                     "y": Y[:, :t_pre].ravel(), "arm": "A"})
                pairs, total = fit(base, units, q)
                cbar = total / len(pairs)
                acc.setdefault(("plain", 0.0), []).append(aa_variance(Y, pairs, t_pre))
                km.setdefault(("plain", 0.0), []).append(mean_km(xyz, pairs))
                for alpha in alphas:
                    Phi, neg = embed(xyz, alpha)
                    worst = min(worst, neg)
                    cols = [f"e{j}" for j in range(Phi.shape[1])]
                    df = base.assign(**{c: np.repeat(Phi[:, j], t_pre) for j, c in enumerate(cols)})
                    for k in ks:
                        pairs, _ = fit(df, units, q, cols, k * cbar)
                        acc.setdefault((alpha, k), []).append(aa_variance(Y, pairs, t_pre))
                        km.setdefault((alpha, k), []).append(mean_km(xyz, pairs))
                if rep % 10 == 9:
                    print(f"  {wname} rep {rep + 1}/{reps} {time.time() - t0:.0f}s", file=log)
            b = np.asarray(acc[("plain", 0.0)])
            for key, values in acc.items():
                a = np.asarray(values)
                ratio = a.mean() / b.mean()
                se = np.sqrt(np.var(a - ratio * b, ddof=1) / len(a)) / b.mean() if len(a) > 1 else float("nan")
                print(json.dumps(dict(world=wname, n=n, Q=q, alpha=key[0], k=key[1], rel=float(np.sqrt(ratio)),
                                      rel_se=float(0.5 * se / np.sqrt(ratio)), km=float(np.mean(km[key])),
                                      min_eig_ratio=worst)), file=log)
        print("# done", file=log)


def variogram(root, columns=("tmax_c", "prcp_mm")):
    """How the variance of the difference of two markets' weekly anomalies grows with their distance: its mean by
    distance bin, its log-log slope on the distance below four caps, and the R^2 of a line in the distance and in
    its square below 1,500 km. Text lines."""
    lines = []
    for column in columns:
        xyz, A = load_markets(root, column)
        A = A / A.std()
        D = _distance.EARTH_RADIUS_KM * np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
        iu = np.triu_indices(len(xyz), 1)
        d = D[iu]
        V = np.array([np.var(A[:, i] - A[:, j]) for i, j in zip(*iu)])
        bins = [0, 150, 300, 500, 750, 1000, 1500, 2000, 3000, 5000]
        lines.append(f"{column} n markets {len(xyz)} pairs {d.size}")
        for lo, hi in zip(bins[:-1], bins[1:]):
            k = (d >= lo) & (d < hi)
            lines.append(f"  {lo:5d}-{hi:5d} km  n {k.sum():5d}  mean var of difference {V[k].mean():.3f}")
        for cap in (500, 1000, 1500, 4000):
            k = (d > 50) & (d < cap)
            slope = np.polyfit(np.log(d[k]), np.log(V[k]), 1)[0]
            lines.append(f"  log-log slope of the variance on distance below {cap} km: {slope:.2f}")
        k = d < 1500
        for name, x in (("d^2", d ** 2), ("d", d)):
            b = np.polyfit(x[k], V[k], 1)
            r = V[k] - np.polyval(b, x[k])
            lines.append(f"  R2 of the variance on {name} below 1500 km: {1 - r.var() / V[k].var():.3f}")
    return lines


def show(paths):
    """The rows of one or more outputs as text: per world and power, the relative error at each weight with its
    standard error, then the mean distance between halves in km (the plain design's first)."""
    lines = []
    for path in paths:
        rows = [json.loads(x) for x in open(path) if x.startswith("{")]
        lines.append(f"{path}: {rows[0]['n']} markets, halves of at most {rows[0]['Q']}" if rows
                     else f"{path}: no rows")
        for world in dict.fromkeys(r["world"] for r in rows):
            mine = [r for r in rows if r["world"] == world]
            plain = next(r for r in mine if r["alpha"] == "plain")
            for alpha in dict.fromkeys(r["alpha"] for r in mine if r["alpha"] != "plain"):
                at = [r for r in mine if r["alpha"] == alpha]
                lines.append(f"  {world:13s} power {alpha}  k " + " ".join(f"{r['k']:g}" for r in at) + "  rel "
                             + " ".join(f"{r['rel']:.3f}({r['rel_se']:.3f})" for r in at)
                             + f"  km {plain['km']:.0f} | " + " ".join(f"{r['km']:.0f}" for r in at))
    return "\n".join(lines)


def main(argv):
    if len(argv) == 2 and argv[0] == "variogram":
        print("\n".join(variogram(argv[1])))
        return
    if len(argv) >= 2 and argv[0] == "show":
        print(show(argv[1:]))
        return
    if len(argv) != 6 or argv[0] != "run":
        raise SystemExit(__doc__)
    run(argv[1], argv[2], int(argv[3]), int(argv[4]), int(argv[5]))


if __name__ == "__main__":
    main(sys.argv[1:])
