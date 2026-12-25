"""Known-truth study of a soft contamination term in PANGEO's design cost (roadmap phase 9, item 3).

The term. A design's groups get independent fair coins. Two markets are on opposite sides always when they sit in
opposite halves of one group, never when they share a half, and with probability 1/2 when they sit in different
groups. With ``b_uv`` the border two markets share, ``B`` the total border, and ``X_k`` and ``S_k`` the border
between and inside the halves of group ``k``, the expected treated-control border is

    B / 2 + (1/2) sum_k (X_k - S_k) = sum_k h_k,    h_k = (1/4) sum_{u in k} deg(u) + (1/2) (X_k - S_k),

``deg(u)`` a market's total border. Each ``h_k`` is at least ``X_k / 2``, so it is non-negative
(:func:`border_term`; the test file checks the sum against every coin of small designs). The soft term adds
``omega * h_k`` to a group's cost. The hard rule (``separate_halves``) forbids a split with ``X_k > 0``.

Markets: a connected set grown along the borders of ``basedata/markets/dma_adjacency.csv`` from a random media
market (:func:`region`). Truth:

    y_it = 100 + N(0, 5^2)_i + lam_i f_t + gamma W_it + e_it,

``f`` an AR(1) factor (0.8), ``lam_i ~ N(1, 0.5^2)``, ``e`` standard normal and ``W_it`` the market's observed
weekly temperature anomaly (week-of-year mean removed, pooled sd 1); ``gamma`` is 1 ("B regional") or 0
("A none"). The design window is 52 weeks and the test 8. Treated markets gain ``tau``, three times the plain
design's A/A standard deviation, and a control market gains ``rho * tau`` times the treated share of its
bordering markets. The estimate is the mean over groups of the treated-minus-control change (test mean less
window mean); its squared error against ``tau`` is averaged over 4,000 coin draws, the same for every design of
a panel.

Designs are exact: every group with halves of at most ``Q`` markets and every split of it is listed, each group
takes its cheapest split under the design's cost, and the library's branch and bound (``mip.solve_partition``)
covers the markets. "plain" is the trajectory cost, "hard" forbids the splits with a border between halves,
"soft k" adds the term at a weight of ``k`` plain mean group costs per half unit of border.

Run (``ROOT`` the repository, single-threaded; rows are appended to ``OUT`` as they finish)::

    python contamination_term.py run ROOT OUT N Q REPS [K,K,...]
    python contamination_term.py show OUT [OUT ...]
"""
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd

from mlsynth.exceptions import MlsynthEstimationError
from mlsynth.utils.pangeo_helpers.mip import solve_partition

T_PRE, T_POST = 52, 8
WORLDS = {"B regional": 1.0, "A none": 0.0}
KS = (0.03, 0.1, 0.3, 1.0, 3.0)
RHOS = (0.0, 0.1, 0.2, 0.4, 0.8)
TAU_SD = 3.0          # the effect, in A/A standard deviations of the plain design
COINS = 4000
COIN = np.random.default_rng(99).choice([-1.0, 1.0], size=(COINS, 64))


def load_markets(root):
    """The media markets present in the three public files: their names, the symmetric border matrix (zero
    diagonal) and the weekly temperature anomalies, weeks by markets, with pooled sd 1."""
    meta = pd.read_csv(f"{root}/basedata/markets/dma_metadata.csv")
    adj = pd.read_csv(f"{root}/basedata/markets/dma_adjacency.csv", index_col=0)
    wx = pd.read_parquet(f"{root}/basedata/markets/dma_weather_weekly.parquet",
                         columns=["dma_code", "week_start", "tmax_c"])
    wide = wx.pivot(index="week_start", columns="dma_code", values="tmax_c").sort_index()
    woy = wide.index.isocalendar().week.to_numpy()
    anom = (wide - wide.groupby(woy).transform("mean")).fillna(0.0)
    anom = anom / float(np.nanstd(anom.to_numpy()))
    meta = meta[meta.dma_name.isin(adj.index) & meta.dma_code.isin(anom.columns)].reset_index(drop=True)
    names = list(meta.dma_name)
    W = adj.loc[names, names].to_numpy(dtype=float)
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0.0)
    return names, W, anom[list(meta.dma_code)].to_numpy()


def region(rng, adj, n):
    """A connected set of ``n`` markets grown along borders from a random start, in the order they joined."""
    if not 1 <= n <= len(adj):
        raise ValueError(f"a region of {n} markets needs between 1 and {len(adj)}")
    while True:
        start = int(rng.integers(len(adj)))
        chosen, frontier = [start], set(np.flatnonzero(adj[start]))
        while len(chosen) < n and frontier:
            nxt = int(rng.choice(sorted(frontier)))
            chosen.append(nxt)
            frontier |= set(np.flatnonzero(adj[nxt]))
            frontier -= set(chosen)
        if len(chosen) == n:
            return np.array(chosen)


def splits(n, q):
    """Every group of ``n`` markets with halves of at most ``q``, as ``(side_a, side_b)``, each split once."""
    out = []
    for size in range(2, 2 * q + 1):
        for g in itertools.combinations(range(n), size):
            for a_size in range(max(1, size - q), min(q, size - 1) + 1):
                for a in itertools.combinations(g, a_size):
                    b = tuple(u for u in g if u not in a)
                    if len(a) < len(b) or (len(a) == len(b) and a < b):
                        out.append((a, b))
    return out


def by_shape(spl):
    """The splits stacked by the sizes of their halves: ``{(|a|, |b|): (rows, IA, IB)}`` as index arrays."""
    shapes = {}
    for j, (a, b) in enumerate(spl):
        rows, ia, ib = shapes.setdefault((len(a), len(b)), ([], [], []))
        rows.append(j)
        ia.append(a)
        ib.append(b)
    return {k: (np.array(r), np.array(ia), np.array(ib)) for k, (r, ia, ib) in shapes.items()}


def border_term(W, IA, IB):
    """For stacked splits of one shape: the border between the halves ``X``, the border inside them ``S``, and the
    term ``h = deg / 4 + (X - S) / 2``, ``deg`` the members' total border."""
    deg = W.sum(axis=1)
    X = W[IA[:, :, None], IB[:, None, :]].sum(axis=(1, 2))
    S = (W[IA[:, :, None], IA[:, None, :]].sum(axis=(1, 2)) + W[IB[:, :, None], IB[:, None, :]].sum(axis=(1, 2))) / 2.0
    return X, S, 0.25 * (deg[IA].sum(axis=1) + deg[IB].sum(axis=1)) + 0.5 * (X - S)


def cheapest_design(group_of, score, n):
    """The cheapest partition of ``n`` markets when each group takes its cheapest split under ``score`` (``inf``
    forbids a split), as split indices; ``None`` when the allowed splits hold no partition."""
    best = {}
    for j, g in enumerate(group_of):
        if np.isfinite(score[j]) and (g not in best or score[j] < score[best[g]]):
            best[g] = j
    cands = [{"members": list(g), "score": float(score[j]), "j": j} for g, j in best.items()]
    if set(range(n)) - {u for g in best for u in g}:
        return None
    try:
        return [c["j"] for c in solve_partition(cands, np.arange(n))]
    except MlsynthEstimationError:
        return None


def panel(rng, anomalies, idx, gamma):
    """One panel on the markets ``idx``: markets by ``T_PRE + T_POST`` weeks."""
    n = len(idx)
    start = int(rng.integers(0, anomalies.shape[0] - T_PRE - T_POST))
    wx = anomalies[start:start + T_PRE + T_POST][:, idx].T
    f = np.zeros(T_PRE + T_POST)
    for t in range(1, f.size):
        f[t] = 0.8 * f[t - 1] + rng.standard_normal()
    lam = rng.normal(1.0, 0.5, n)
    return 100 + rng.normal(0, 5, n)[:, None] + lam[:, None] * f[None] + gamma * wx + rng.standard_normal((n, f.size))


def split_stats(Y, W, shapes, n_splits):
    """Per split: the trajectory cost on the window, the change of the halves' gap from the window to the test,
    and the border between halves, inside them and the term ``h``."""
    cost, delta, X, S, h = (np.empty(n_splits) for _ in range(5))
    for rows, IA, IB in shapes.values():
        g = Y[IA].mean(axis=1) - Y[IB].mean(axis=1)
        r = g[:, :T_PRE] - g[:, :T_PRE].mean(axis=1, keepdims=True)
        cost[rows] = (r * r).sum(axis=1)
        delta[rows] = g[:, T_PRE:].mean(axis=1) - g[:, :T_PRE].mean(axis=1)
        X[rows], S[rows], h[rows] = border_term(W, IA, IB)
    return cost, delta, X, S, h


def coin_errors(sel, spl, delta, W, tau, rhos=RHOS, coin=COIN):
    """A design's A/A variance, its mean exposure (the treated share of a control market's bordering markets) and
    its mean squared error at each spillover rate, over the coins. The noise term's square is exact; the two
    spillover terms are averaged over the coins."""
    K, n = len(sel), len(W)
    deg = W.sum(axis=1)
    s = coin[:, :K]
    treated = np.zeros((len(coin), n))
    for p, j in enumerate(sel):
        treated[:, list(spl[j][0])] = s[:, [p]] > 0
        treated[:, list(spl[j][1])] = s[:, [p]] < 0
    expo = (treated @ W) / np.maximum(deg, 1.0)
    spill = np.zeros((len(coin), K))
    for p, j in enumerate(sel):
        la, lb = list(spl[j][0]), list(spl[j][1])
        spill[:, p] = np.where(s[:, p] > 0, expo[:, lb].mean(axis=1), expo[:, la].mean(axis=1))
    noise = (s * delta[sel][None]).mean(axis=1)
    e = spill.mean(axis=1)
    aa = float((delta[sel] ** 2).sum()) / K ** 2
    mse = {r: aa - 2.0 * r * tau * float((noise * e).mean()) + (r * tau) ** 2 * float((e * e).mean()) for r in rhos}
    return aa, float(e.mean()), mse


def run(root, out, n, q, reps, ks=KS, rhos=RHOS):
    """The study at ``n`` markets and halves of at most ``q``: one line per panel and one JSON row per world and
    design, appended to ``out`` as they finish."""
    names, ADJ, A = load_markets(root)
    spl = splits(n, q)
    group_of = [tuple(sorted(a + b)) for a, b in spl]
    shapes = by_shape(spl)
    with open(out, "a", buffering=1) as log:
        print(f"# n={n} Q={q} reps={reps} markets={len(names)} borders={int(ADJ.sum() / 2)}", file=log)
        print(f"# splits={len(spl)} groups={len(set(group_of))}", file=log)
        acc = {}
        for wname, gamma in WORLDS.items():
            t0 = time.time()
            for rep in range(reps):
                rng = np.random.default_rng(1000 * rep + 7)
                idx = region(rng, ADJ, n)
                W = ADJ[np.ix_(idx, idx)]
                Y = panel(rng, A, idx, gamma)
                cost, delta, X, S, h = split_stats(Y, W, shapes, len(spl))
                designs = {"plain": cheapest_design(group_of, cost, n)}
                base = float(np.mean(cost[designs["plain"]]))
                designs["hard"] = cheapest_design(group_of, np.where(X > 0, np.inf, cost), n)
                for k in ks:
                    designs[f"soft {k}"] = cheapest_design(group_of, cost + (k * base / 0.5) * h, n)
                plain = designs["plain"]
                tau = TAU_SD * float(np.sqrt((delta[plain] ** 2).sum()) / len(plain))
                for dname, sel in designs.items():
                    a = acc.setdefault((wname, dname), {"n": 0, "infeasible": 0, "cost": [], "share": [], "aa": [],
                                                        "groups": [], "expo": [], **{f"mse{r}": [] for r in rhos}})
                    if sel is None:
                        a["infeasible"] += 1
                        continue
                    aa, expo, mse = coin_errors(sel, spl, delta, W, tau, rhos)
                    a["n"] += 1
                    a["cost"].append(float(cost[sel].sum()))
                    a["share"].append(0.5 + float((X[sel] - S[sel]).sum()) / W.sum())
                    a["aa"].append(aa)
                    a["groups"].append(len(sel))
                    a["expo"].append(expo)
                    for r in rhos:
                        a[f"mse{r}"].append(mse[r])
                print(f"  {wname} rep {rep + 1}/{reps} {time.time() - t0:.0f}s", file=log)
            for dname in ["plain", "hard"] + [f"soft {k}" for k in ks]:
                print(json.dumps(summary_row(wname, dname, n, q, acc, rhos)), file=log)
        print("# done", file=log)


def summary_row(wname, dname, n, q, acc, rhos=RHOS):
    """One world and design against the plain design of the same panels. The ratios are reported only when the
    design exists on every panel (the hard rule can forbid every partition)."""
    plain, a = acc[(wname, "plain")], acc[(wname, dname)]
    row = {"world": wname, "n": n, "Q": q, "design": dname, "fits": a["n"], "infeasible": a["infeasible"]}
    if not a["n"]:
        return row
    row["share"] = float(np.mean(a["share"]))
    row["groups"] = float(np.mean(a["groups"]))
    row["exposure"] = float(np.mean(a["expo"]))
    if a["infeasible"]:
        row["cost_rel"] = row["aa_rel"] = float("nan")
        return row
    row["cost_rel"] = float(np.mean(a["cost"]) / np.mean(plain["cost"]))
    row["aa_rel"] = float(np.sqrt(np.mean(a["aa"]) / np.mean(plain["aa"])))
    for r in rhos:
        ratio = np.sqrt(np.mean(a[f"mse{r}"]) / np.mean(plain[f"mse{r}"]))
        d = np.array(a[f"mse{r}"]) - np.array(plain[f"mse{r}"])
        se = d.std(ddof=1) / np.sqrt(d.size) / (2 * np.mean(plain[f"mse{r}"]) * ratio) if d.size > 1 else float("nan")
        row[f"rmse_rel_{r}"] = float(ratio)
        row[f"rmse_se_{r}"] = float(se)
    return row


def show(paths):
    """The logs' rows as text: window cost, expected border share, exposure, groups, then the error ratio (and
    its standard error) at each spillover rate."""
    lines = []
    for path in paths:
        lines.append(path.split("/")[-1])
        with open(path) as fh:
            for line in fh:
                if line.startswith("#") and "n=" in line:
                    lines.append("  " + line.strip())
                if not line.startswith("{"):
                    continue
                r = json.loads(line)

                def f(k):
                    return f"{r[k]:.3f}" if k in r and r[k] == r[k] else "  nan"

                rates = sorted(float(k[len("rmse_rel_"):]) for k in r if k.startswith("rmse_rel_"))
                lines.append(f"  {r['world'][:1]} {r['design']:10s} fits={r['fits']:3d} inf={r['infeasible']:3d} "
                             f"cost={f('cost_rel')} share={f('share')} expo={f('exposure')} "
                             f"K={r.get('groups', 0):.1f} | "
                             + " ".join(f"{f(f'rmse_rel_{x}')}({f(f'rmse_se_{x}')})" for x in rates))
    return "\n".join(lines)


def main(argv):
    if len(argv) >= 2 and argv[0] == "show":
        print(show(argv[1:]))
        return
    if len(argv) not in (6, 7) or argv[0] != "run":
        raise SystemExit(__doc__)
    ks = tuple(float(x) for x in argv[6].split(",")) if len(argv) == 7 else KS
    run(argv[1], argv[2], int(argv[3]), int(argv[4]), int(argv[5]), ks)


if __name__ == "__main__":
    main(sys.argv[1:])
