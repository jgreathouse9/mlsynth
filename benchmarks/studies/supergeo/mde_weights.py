"""The MDE objective at 40 markets: the squared-weight cost, the score after it has chosen, and one-SE rules
(jgreathouse9/mlsynth#1394, steps 2 to 4).

A design's variance is ``sum_p w_p^2 s_p^2``, ``w_p`` a group's share of the market weight (both halves) and
``s_p^2`` its noise variance. PANGEO sums the groups' costs unweighted ("today's cost"). The squared-weight cost
multiplies each group's cost by the square of its weight. Both are solved exactly at rising floors on the number
of groups (:func:`exact_path`), which lists every design that can win when more groups at no more cost is better.
Each design is scored three ways: in sample, on a held-out window (weeks ``TD`` to ``T0``), and by its true
standard error and true MDE, the effect at which the sign-flip test reaches 80% power at the 5% level on futures
no design saw (:func:`true_mde`).

Panels: five simulated structures (:data:`SC`) and store sales (``basedata/walmart_weekly_sales.csv``, 100 times
the log, up to 45 stores). 52 weeks are seen, 36 design and 16 held out, and the experiment lasts 4. Market
weights: ``equal``; ``indep``, log-normal with sd of the log 0.8, independent of the noise; ``size``, the same
weights with a market's own noise sd falling as weight^(-1/2) (on the store panel the weight is the store's mean
sales over the design window).

Rows of the output, one per panel and arm: the two paths' designs ("path now", "path var") with ``K`` groups,
their in-sample, held-out and true standard errors and MDEs, the largest group weight over the mean (``w_max``),
the sign-flip multiplier of the held-out score (``mult``) and the held-out window's weekly variances (``vt``, so
that ``se_ho^2`` is their mean; ``var_in`` is the squared-weight cost over the squared number of markets); then
the chosen arms, each a copy of one path row.

:func:`check` holds the exact path to a dynamic program over market sets on small panels, under both costs and
both kinds of weight, and runs before every study.

Run (single-threaded solves; ``PROCESSES`` panels at a time; rows are written as panels finish)::

    NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        python mde_weights.py run MARKETS SIZE REPS WEIGHTS OUT.csv [PROCESSES]
    python mde_weights.py tables OUT.csv [OUT.csv ...]
"""
import contextlib
import csv
import dataclasses
import functools
import itertools
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

import mlsynth.utils.pangeo_helpers.columns as col
from mlsynth.utils.pangeo_helpers.power import _flip_multiplier

A, P, T0, X = 0.05, 0.8, 52, 4          # level, power, weeks seen, experiment weeks
TD = 36                                  # design weeks; the held-out window is weeks TD to T0
ROOT = Path(__file__).resolve().parents[3]
SC = {"twins": dict(tw=1), "hard to match": dict(), "small groups help": dict(eps=0.3, q=2),
      "mostly noise": dict(lam=0.3), "unequal noise": dict(un=0.8)}
WEIGHTS = ("equal", "indep", "size")
KEY = ["weights", "sc", "seed"]


# ---------------------------------------------------------------- the check's oracle: a dynamic program
def groups(N, Q):
    """Every group with halves of at most ``Q`` and every split of it once: ``(market bitmask, half, half)``."""
    out = []
    for s in range(2, 2 * Q + 1):
        for g in itertools.combinations(range(N), s):
            for a in range(max(1, s - Q), min(Q, s - 1) + 1):
                for h in itertools.combinations(g, a):
                    if (2 * a == s and g[0] not in h) or 2 * a > s:
                        continue
                    out.append((sum(1 << i for i in g), h, tuple(i for i in g if i not in h)))
    return out


@njit(cache=True)
def _dp(N, gm, gc, start, Kmax):
    M = 1 << N
    f = np.full((M, Kmax + 1), np.inf)
    f[0, 0] = 0.0
    for m in range(1, M):
        low = 0
        while not (m >> low) & 1:
            low += 1
        for j in range(start[low], start[low + 1]):
            if gm[j] & ~m:
                continue
            r = m ^ gm[j]
            for k in range(1, Kmax + 1):
                v = f[r, k - 1] + gc[j]
                if v < f[m, k]:
                    f[m, k] = v
    return f[M - 1]


def dp_path(N, Q, Y, u, sq):
    """The cheapest cost at each exact number of groups, by a dynamic program over market sets."""
    gs = groups(N, Q)
    D = np.zeros((len(gs), N))
    W = np.zeros(len(gs))
    for r, (_, a, b) in enumerate(gs):
        a, b = list(a), list(b)
        D[r, a] = u[a] / u[a].sum()
        D[r, b] = -u[b] / u[b].sum()
        W[r] = u[a].sum() + u[b].sum()
    g = D @ Y
    g -= g.mean(1, keepdims=True)
    ss = (g ** 2).sum(1)
    gm = np.array([x[0] for x in gs])
    uq, inv = np.unique(gm, return_inverse=True)
    o = np.lexsort((ss, inv))
    first = o[np.unique(inv[o], return_index=True)[1]]
    c = ss[first] * (W[first] ** 2 if sq else 1.0)
    low = np.array([(int(m) & -int(m)).bit_length() - 1 for m in uq])
    o = np.argsort(low, kind="stable")
    return _dp(N, uq[o], c[o], np.searchsorted(low[o], np.arange(N + 1)), N // 2)


# ---------------------------------------------------------------- the exact path under either cost
@contextlib.contextmanager
def squared_weight_cost(mult):
    """Inside the block, the library's scorer returns each group's cost times the square of its members' summed
    ``mult``, with the cost's bounds moved outward by one unit in the last place. The scorer is put back on
    exit."""
    original = col.score_columns

    def scored(*a, **k):
        p = original(*a, **k)
        mem = np.asarray(p.members)
        m = np.where(mem >= 0, mult[np.clip(mem, 0, None)], 0.0).sum(1) ** 2
        return dataclasses.replace(p, cost=p.cost * m, cost_lo=np.nextafter(p.cost_lo * m, -np.inf).clip(0),
                                   cost_up=np.nextafter(p.cost_up * m, np.inf))

    col.score_columns = scored
    try:
        yield
    finally:
        col.score_columns = original


def exact_path(N, Q, Y, u, sq):
    """PANGEO's exact search at rising floors on the number of groups: ``{K: design}``, and one row per solve
    ``(N, Q, sq, floor, K, search, gap, seconds)``."""
    out, stats = {}, []
    weights = None if np.all(u == u[0]) else u
    with squared_weight_cost(u / u.sum() * N) if sq else contextlib.nullcontext():
        k = -(-N // (2 * Q))
        while k <= N // 2:
            t = time.time()
            ch, d = col.solve_exact(np.arange(N), Y, Q, min_pairs=k, unit_weights=weights)
            stats.append((N, Q, int(sq), k, len(ch), d["search"], d["mip_gap"], round(time.time() - t, 3)))
            out[len(ch)] = ch
            k = len(ch) + 1
    return out, stats


# ---------------------------------------------------------------- scoring a design
def plug(w, sd):
    """The standard error from the groups' weights and noise sds, and the library's sign-flip MDE at it."""
    se = float(np.sqrt((w ** 2 * sd ** 2).sum()))
    return se, _flip_multiplier(len(w), A, P, sd, se) * se


def true_mde(w, E, rng):
    """From ``E``, unseen group errors (futures by groups): the true standard error, and the effect at which the
    sign-flip test rejects in 80% of futures, by bisection. Infinite below six groups, where the test cannot
    reject at 5%."""
    K = len(w)
    se = np.sqrt((w ** 2 * (E ** 2).mean(0)).sum())
    if K < 6:
        return se, np.inf
    if K <= 11:
        S = np.c_[np.ones(2 ** (K - 1)), np.array(list(itertools.product((1.0, -1.0), repeat=K - 1)))]
    else:
        S = np.r_[np.ones((1, K)), rng.choice((-1.0, 1.0), (1999, K))]
    Z = np.repeat(E, max(1, 800 // len(E)), 0)
    Z = Z * rng.choice((-1.0, 1.0), Z.shape) * w
    B = Z @ S.T
    h = S @ w
    lo, hi = 0.0, 40 * se
    for _ in range(22):
        t = (lo + hi) / 2
        R = np.abs(B + t * h)
        p = (R >= R[:, :1] - 1e-12).mean(1)
        if (p <= A).mean() >= P:
            hi = t
        else:
            lo = t
    return se, hi


# ---------------------------------------------------------------- panels
def market_weights(mode, N, rng):
    if mode not in WEIGHTS:
        raise ValueError(f"weights must be one of {WEIGHTS}, not {mode!r}")
    return np.ones(N) if mode == "equal" else np.exp(0.8 * rng.normal(size=N))


def sim(name, N, seed, mode, H=400):
    """A simulated panel: the ``T0`` weeks seen, ``H`` futures of the experiment's mean, the market weights and
    the panel's generator."""
    s = dict(tw=0, eps=1.0, lam=1.0, un=0.0, q=3) | SC[name]
    r = np.random.default_rng([seed, N, list(SC).index(name)])
    q = s["q"]
    L = r.normal(size=(N, q)) * s["lam"]
    if s["tw"]:
        L = np.repeat(L[:N // 2], 2, 0) + 0.15 * r.normal(size=(N, q))
    sg = s["eps"] * np.exp(s["un"] * r.normal(size=N))

    def ar(shape, n, z0=None):
        z = r.normal(size=shape + (n,))
        o = z.copy()
        for t in range(n):
            if t or z0 is not None:
                o[..., t] = 0.5 * (o[..., t - 1] if t else z0) + np.sqrt(0.75) * z[..., t]
        return o

    F = ar((q,), T0)
    e = ar((N,), T0)
    F2 = ar((H, q), X, F[:, -1]).mean(2)
    e2 = ar((H, N), X, e[:, -1]).mean(2)
    lvl = 10 * r.normal(size=(N, 1))
    u = market_weights(mode, N, np.random.default_rng([seed, N, 7]))
    if mode == "size":
        sg = sg * (u / np.median(u)) ** -0.5
    Y = L @ F + sg[:, None] * e + lvl
    lev = Y.mean(1) - (L @ F + sg[:, None] * e).mean(1)
    return Y, (F2 @ L.T + sg * e2 + lev), u, r


@functools.lru_cache(maxsize=1)
def _stores():
    return pd.read_csv(ROOT / "basedata" / "walmart_weekly_sales.csv").pivot(
        index="store", columns="week", values="sales").to_numpy(float)


def store_sales(N, seed, mode):
    """``N`` stores drawn from the public weekly sales panel, in 100 times the log; the futures are every later
    window of the experiment's length."""
    W = _stores()
    r = np.random.default_rng([seed, N, 99])
    raw = W[r.choice(len(W), N, replace=False)]
    y = 100 * np.log(raw)
    if mode == "size":
        u = raw[:, :TD].mean(1) / np.median(raw[:, :TD].mean(1))
    else:
        u = market_weights(mode, N, np.random.default_rng([seed, N, 7]))
    return y[:, :T0], np.array([y[:, s:s + X].mean(1) for s in range(T0, y.shape[1] - X + 1)]), u, r


def evaluate(ch, Y, fut, u, rng):
    """One design's scores. ``fut`` is the futures less each market's mean over the weeks seen."""
    N = Y.shape[0]
    C = np.zeros((len(ch), N))
    w = np.zeros(len(ch))
    for i, c in enumerate(ch):
        sa, sb = list(c["side_a"]), list(c["side_b"])
        C[i, sa] = u[sa] / u[sa].sum()
        C[i, sb] = -u[sb] / u[sb].sum()
        w[i] = u[sa].sum() + u[sb].sum()
    w = w / w.sum()
    G = C @ Y
    g = G[:, :TD] - G[:, :TD].mean(1, keepdims=True)
    ss = (g ** 2).sum(1)
    dev = G[:, TD:] - G[:, :TD].mean(1, keepdims=True)
    i = plug(w, np.sqrt(ss / TD))
    h = plug(w, np.sqrt((dev ** 2).mean(1)))
    t = true_mde(w, fut @ C.T, rng)
    vt = (w[:, None] ** 2 * dev ** 2).sum(0)
    return dict(K=len(ch), cost=ss.sum(), var_in=float((w ** 2 * ss).sum()), se_in=i[0], mde_in=i[1], se_ho=h[0],
                mde_ho=h[1], se=t[0], mde=t[1], w_max=float(w.max() * len(w)), mult=h[1] / h[0],
                vt="|".join(f"{x:.6g}" for x in vt))


def job(args):
    """One panel: its rows and its solves. ``args`` is ``(structure, N, Q, seed, weights)``."""
    name, N, Q, seed, mode = args
    warnings.simplefilter("ignore")
    Y, fut, u, r = store_sales(N, seed, mode) if name == "store sales" else sim(name, N, seed, mode)
    fut = fut - Y.mean(1)
    Z = Y[:, :TD]
    now, stats_now = exact_path(N, Q, Z, u, False)
    var, stats_var = exact_path(N, Q, Z, u, True)
    head = dict(sc=name, N=N, Q=Q, seed=seed, weights=mode)

    def row(arm, ch):
        d = evaluate(ch, Y, fut, u, r)
        return head | dict(arm=arm, K=d.pop("K")) | d

    U = [row("path now", x) for x in now.values()]
    V = [row("path var", x) for x in var.values()]
    q1 = max(U, key=lambda d: d["K"])
    lg = min(U, key=lambda d: d["cost"])

    def best(rows, m):
        return min(rows, key=lambda d: (d["mde_" + m], d["se_" + m]))

    chosen = [q1 | dict(arm="pairs only"), lg | dict(arm="today, cheapest"),
              best([q1, lg], "ho") | dict(arm="today, automatic"),
              best(U, "ho") | dict(arm="today's cost, held-out K"),
              best(V, "ho") | dict(arm="squared weight, held-out K"),
              best(U, "in") | dict(arm="today's cost, in-sample K"),
              best(V, "in") | dict(arm="squared weight, in-sample K"),
              min(U, key=lambda d: d["mde"]) | dict(arm="today's cost, oracle K"),
              min(V, key=lambda d: d["mde"]) | dict(arm="squared weight, oracle K"),
              min(V, key=lambda d: d["K"]) | dict(arm="squared weight, cheapest")]
    return U + V + chosen, stats_now + stats_var


def check(N=14, panels=3):
    """The exact path against the dynamic program, under equal and unequal weights and both costs: the number of
    floors compared. Raises ``AssertionError`` on the first that differs."""
    r = np.random.default_rng(0)
    Q, n = 2, 0
    for rep in range(panels):
        Y = r.normal(size=(N, 3)) @ r.normal(size=(3, TD)) + 0.5 * r.normal(size=(N, TD))
        for u in (np.ones(N), np.exp(0.8 * r.normal(size=N))):
            for sq in (False, True):
                f = dp_path(N, Q, Y, u / u.sum() * N, sq)
                designs, _ = exact_path(N, Q, Y, u, sq)
                for K, ch in designs.items():
                    c = sum(x["score"] for x in ch)
                    floor = min(f[k] for k in range(K, N // 2 + 1))
                    assert abs(c - floor) <= 1e-8 * max(floor, 1e-12), (rep, sq, K, c, floor)
                    n += 1
    return n


def run(N, Q, reps, mode, out, procs=1):
    """The study: every structure at ``reps`` seeds, rows to ``out`` and solves beside it, progress to stdout."""
    market_weights(mode, 1, np.random.default_rng(0))
    print(f"exact path equals the dynamic program on {check()} floors", flush=True)
    t0 = time.time()
    names = list(SC) + (["store sales"] if N <= 45 else [])
    jobs = [(s, N, Q, i, mode) for i in range(reps) for s in names]
    with open(out, "w", newline="", buffering=1) as fh, \
            open(str(out).replace(".csv", "_solves.csv"), "w", buffering=1) as gh, Pool(procs) as pool:
        gh.write("N,Q,sq,floor,K,search,gap,seconds\n")
        writer = None
        for i, (rows, stats) in enumerate(pool.imap_unordered(job, jobs)):
            if writer is None:
                writer = csv.DictWriter(fh, rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            gh.writelines(",".join(map(str, x)) + "\n" for x in stats)
            print(i + 1, len(jobs), round(time.time() - t0, 1), flush=True)


# ---------------------------------------------------------------- tables
def _ratio(a, b):
    """The geometric mean of a / b over panels, with the standard error of the mean log ratio."""
    x = np.log(np.asarray(a, float)) - np.log(np.asarray(b, float))
    x = x[np.isfinite(x)]
    return f"{np.exp(x.mean()):.3f} ({x.std(ddof=1) / np.sqrt(len(x)):.3f})" if len(x) > 1 else "nan"


def _gm(x):
    x = np.asarray(x, float)
    return f"{np.exp(x.mean()):.3f} ({x.std(ddof=1) / np.sqrt(len(x)):.3f})" if len(x) > 1 else "nan"


def both_paths(df):
    """Per panel, the row of least held-out MDE among the two paths together (ties to the lower held-out standard
    error), as an arm named "both paths, held-out K"."""
    paths = df[df.arm.isin(["path now", "path var"])].sort_values(["mde_ho", "se_ho"], kind="stable")
    return paths.groupby(KEY, sort=False).head(1).assign(arm="both paths, held-out K")


def step2(df):
    """The squared-weight cost against today's, in true MDE: per weights and structure, then over structures.
    ``both_over_today`` is the choice among the two paths together over the choice on today's path."""
    df = pd.concat([df, both_paths(df)], ignore_index=True)
    arm = {a: df[df.arm == a].set_index(KEY) for a in df.arm.unique()}
    T, U, V = arm["today, automatic"], arm["today's cost, held-out K"], arm["squared weight, held-out K"]
    UO, VO = arm["today's cost, oracle K"], arm["squared weight, oracle K"]
    UC, VC = arm["today, cheapest"], arm["squared weight, cheapest"]
    W = arm["both paths, held-out K"].reindex(U.index)
    rows, totals = [], []
    for (w, sc), _ in T.groupby(level=[0, 1]):
        t, u, v, uo, vo, uc, vc, b = (x.loc[(w, sc)] for x in (T, U, V, UO, VO, UC, VC, W))
        rows.append(dict(weights=w, sc=sc, n=len(t), search_today=_ratio(u.mde, t.mde),
                         search_squared=_ratio(v.mde, t.mde), squared_over_today=_ratio(v.mde, u.mde),
                         both_over_today=_ratio(b.mde, u.mde),
                         oracle_squared_over_today=_ratio(vo.mde, uo.mde), cheapest_se=_ratio(vc.se, uc.se),
                         K_today=f"{u.K.mean():.1f}", K_sq=f"{v.K.mean():.1f}", wmax=f"{u.w_max.mean():.2f}"))
    for w in T.index.get_level_values(0).unique():
        totals.append(dict(weights=w, squared_over_today=_ratio(V.loc[w].mde, U.loc[w].mde),
                           both_over_today=_ratio(W.loc[w].mde, U.loc[w].mde),
                           oracle_squared_over_today=_ratio(VO.loc[w].mde, UO.loc[w].mde),
                           search_today=_ratio(U.loc[w].mde, T.loc[w].mde),
                           search_squared=_ratio(V.loc[w].mde, T.loc[w].mde)))
    return pd.DataFrame(rows), pd.DataFrame(totals)


def matched(df):
    """The two paths' designs at the same number of groups: squared-weight over today's cost."""
    key = KEY + ["K"]
    J = df[df.arm == "path now"].set_index(key).join(df[df.arm == "path var"].set_index(key), lsuffix="_u",
                                                     rsuffix="_v", how="inner").reset_index()
    J = J[np.isfinite(J.mde_u) & np.isfinite(J.mde_v)]

    def g(a, b):
        return float(np.exp(np.mean(np.log(a) - np.log(b))))

    rows = [dict(weights=w, sc=sc, rows=len(d), se=g(d.se_v, d.se_u), mde=g(d.mde_v, d.mde_u),
                 se_in=g(d.se_in_v, d.se_in_u), se_ho=g(d.se_ho_v, d.se_ho_u), wmax_u=d.w_max_u.mean(),
                 wmax_v=d.w_max_v.mean(), mult_true_u=g(d.mde_u, d.se_u), mult_true_v=g(d.mde_v, d.se_v))
            for (w, sc), d in J.groupby(["weights", "sc"])]
    totals = [dict(weights=w, sc="all", rows=len(d), se=g(d.se_v, d.se_u), mde=g(d.mde_v, d.mde_u),
                   se_in=g(d.se_in_v, d.se_in_u), se_ho=g(d.se_ho_v, d.se_ho_u), wmax_u=d.w_max_u.mean(),
                   wmax_v=d.w_max_v.mean(), mult_true_u=g(d.mde_u, d.se_u), mult_true_v=g(d.mde_v, d.se_v))
              for w, d in J.groupby("weights")]
    return pd.DataFrame(rows + totals).round(3)


def cross_check(df):
    """Each path against the other's designs, a condition every exact path meets: the design a path returns at a
    floor on the number of groups costs no more, under that path's cost, than the other path's design at the same
    floor. Returns the number of comparisons and of violations (relative excess above 1e-9)."""
    n = bad = 0
    for _, g in df.groupby(KEY):
        U = g[g.arm == "path now"].sort_values("K")
        V = g[g.arm == "path var"].sort_values("K")
        for mine, other, cost in ((V, U, "var_in"), (U, V, "cost")):
            for r in other.itertuples():
                at = mine[mine.K >= r.K]
                if len(at):
                    n += 1
                    bad += bool(at.iloc[0][cost] > getattr(r, cost) * (1 + 1e-9))
    return n, bad


def steps34(df):
    """Per panel, from today's path and the held-out window's weekly variances: step 3's log ratios (the chosen
    row's score on the half that chose it over the other half; the same for the pairs-only row; the true MDE of
    the half window's choice over the full window's; the full window's chosen score, and the pairs-only score,
    over the truth) and step 4's (the true MDE over the pairs-only design's under each rule: ``automatic``, the
    plain sweep's choice, the lower score of the pairs-only row and the cheapest row; ``mde_min``, the least
    score on the path; ``one_se``, the most groups within one standard error of the least; ``keep_pairs`` and
    ``keep_auto``, the pairs-only row or the plain sweep's choice unless the least score is more than one
    standard error below it)."""
    Pn = df[df.arm == "path now"].copy()
    Pn["vt"] = Pn.vt.map(lambda s: np.array([float(x) for x in s.split("|")]))
    B = len(Pn.vt.iloc[0])
    H1, H2, ALL = np.arange(B // 2), np.arange(B // 2, B), np.arange(B)
    out3, out4 = [], []
    for (w, sc, seed), g in Pn.groupby(KEY):
        rows = list(g.sort_values("K").itertuples())

        def score(wk):
            return np.array([r.mult * np.sqrt(r.vt[wk].mean()) for r in rows])

        full, a, b = score(ALL), score(H1), score(H2)
        true = np.array([r.mde for r in rows])
        K = np.array([r.K for r in rows])
        pairs = int(np.argmax(K))
        i16, ia, ib = int(np.argmin(full)), int(np.argmin(a)), int(np.argmin(b))
        out3.append(dict(weights=w, sc=sc, rows=len(rows),
                         same=np.log(a[ia] / b[ia]) / 2 + np.log(b[ib] / a[ib]) / 2,
                         fixed=np.log(a[pairs] / b[pairs]) / 2 + np.log(b[pairs] / a[pairs]) / 2,
                         half_vs_full=np.log(true[ia] / true[i16]) / 2 + np.log(true[ib] / true[i16]) / 2,
                         full_vs_truth=np.log(full[i16] / true[i16]),
                         pairs_vs_truth=np.log(full[pairs] / true[pairs])))
        se = full / np.sqrt(2 * (B - 1))                     # the library's small-sample SE of a score
        ok = np.flatnonzero(full <= full[i16] + se[i16])
        i1se = int(ok[np.argmax(K[ok])])                     # the most groups within one SE of the least score
        keep = pairs if full[pairs] <= full[i16] + se[i16] else i16
        cheap = int(np.argmin([r.cost for r in rows]))
        auto = pairs if (full[pairs], rows[pairs].se_ho) <= (full[cheap], rows[cheap].se_ho) else cheap
        keep_auto = auto if full[auto] <= full[i16] + se[i16] else i16
        out4.append(dict(weights=w, sc=sc, seed=seed, automatic=np.log(true[auto] / true[pairs]),
                         mde_min=np.log(true[i16] / true[pairs]),
                         one_se=np.log(true[i1se] / true[pairs]), keep_pairs=np.log(true[keep] / true[pairs]),
                         keep_auto=np.log(true[keep_auto] / true[pairs]),
                         oracle=np.log(true.min() / true[pairs]), moved_min=float(i16 != pairs),
                         moved_1se=float(i1se != pairs), moved_auto=float(keep_auto != auto)))
    return pd.DataFrame(out3), pd.DataFrame(out4)


def tables(paths):
    """Every table as text, from one or more output files."""
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    lines = ["panels per weights and structure:",
             df[df.arm == "pairs only"].groupby(["weights", "sc"]).size().unstack(0).to_string()]
    n, bad = cross_check(df)
    lines += ["", f"each path against the other's designs at the same floor: {n} comparisons, {bad} violations"]
    by, total = step2(df)
    lines += ["", "STEP 2. True MDE: geometric mean of ratios (se of the mean log ratio)", by.to_string(index=False),
              "over structures:", total.to_string(index=False),
              "", "The two paths at the same number of groups: squared-weight over today's cost",
              matched(df).to_string(index=False)]
    d3, d4 = steps34(df)
    c3 = ["same", "fixed", "half_vs_full", "full_vs_truth", "pairs_vs_truth"]
    c4 = ["automatic", "mde_min", "one_se", "keep_pairs", "keep_auto", "oracle"]
    lines += ["", "STEP 3. The score after it has chosen (ratios; halves of the held-out window)",
              d3.groupby(["weights", "sc"]).agg(rows=("rows", "mean"), **{c: (c, _gm) for c in c3}).to_string(),
              "over structures:", d3.groupby("weights").agg(**{c: (c, _gm) for c in c3}).to_string(),
              "", "STEP 4. True MDE over the pairs-only design's, by rule on the held-out scores (today's cost)",
              d4.groupby(["weights", "sc"]).agg(**{c: (c, _gm) for c in c4}, moved_min=("moved_min", "mean"),
                                                moved_1se=("moved_1se", "mean"),
                                                moved_auto=("moved_auto", "mean")).to_string(),
              "over structures:", d4.groupby("weights").agg(**{c: (c, _gm) for c in c4}).to_string()]
    return "\n".join(lines)


def main(argv):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    if len(argv) >= 2 and argv[0] == "tables":
        print(tables(argv[1:]))
        return
    if len(argv) not in (6, 7) or argv[0] != "run":
        raise SystemExit(__doc__)
    run(int(argv[1]), int(argv[2]), int(argv[3]), argv[4], argv[5], int(argv[6]) if len(argv) == 7 else 1)


if __name__ == "__main__":
    main(sys.argv[1:])
