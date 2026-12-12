"""Time-varying covariate paths in PANGEO's design cost, illustrated at 28 markets.

Each market has three weekly series: sales (the KPI), temperature and rainfall. The design should pair markets
whose sales move together and whose weather moves together, since a market whose weather diverges from its
partner's after launch carries a sales gap the treatment did not cause.

Cost. Each series is centred per market over the design window, scaled to sales' pooled standard deviation,
weighted (sales 1, temperature and rainfall ``w`` each) and stacked along time into one row per market. PANGEO's
scorer on the stacked rows is then the sum over series of ``w_v`` times the squared gap of that series, since
each block's gap has mean zero and the fitted level is zero (``stacked_cost`` checks this against the
per-series sum). ``w = 0`` is today's design on sales alone. The design is the exact optimum of each arm
(``columns.solve_exact``, Q = 2: groups of 2 to 4 markets).

Panel (from the partial Tucker experiment, scratch ``q34/tucker_poc.py``). 28 markets in 4 climate communities
of 7. Three seasonal factors: the annual cycle (sine and cosine, period 52) and a persistent weather shock
(AR(1), 0.7). Temperature and rainfall load on them with community loadings plus a market spread (sd 0.5),
plus noise (sd 0.5). Sales load on the same factors (community loadings plus spread), on 2 demand factors (AR(1),
0.5; community loadings plus spread), on 2 masking factors whose loadings ignore the community (sd 1.5), plus
noise (sd 1). Design window 52 weeks, held out the next 52.

Measured per arm and seed: the share of groups whose halves hold the same climate communities, and the share
whose markets all share one; the in-sample sales
cost and the held-out sales, temperature and rainfall costs of the chosen groups, each over the sales-only
design's; and the solve time.

Budget and minimax-regret arms: see the section on them below.

Run: ``python -I covariate_paths.py <repo root> [--frontier | --lagrange | --lagrange28] <out.jsonl> <first seed> <seeds>``;
``python -I covariate_paths.py <repo root> --frontier-summary <out.jsonl>``;
``python -I covariate_paths.py <repo root> --summary <out.jsonl>``.
"""
import json
import math
import sys
import time

import numpy as np

try:  # numba compiles the table's costs; without it the same loop runs interpreted
    from numba import njit
except ImportError:  # pragma: no cover - the suite runs with numba installed
    def njit(*args, **kwargs):
        return lambda f: f

N, K, TD, TH, BURN, Q = 28, 4, 52, 52, 200, 2
SERIES = ("sales", "temperature", "rainfall")
WEIGHTS = (0.0, 0.25, 1.0)


def _ar1(rng, k, T, phi):
    e = rng.standard_normal((k, T + BURN))
    F = np.zeros_like(e)
    for t in range(1, F.shape[1]):
        F[:, t] = phi * F[:, t - 1] + e[:, t]
    return F[:, BURN:]


def panel(seed, n=N, k=K, spread=0.5, mask=1.0):
    """Design and held-out arrays, markets x weeks x series (sales, temperature, rainfall), and each market's
    climate community."""
    rng = np.random.default_rng(seed)
    T = TD + TH
    t = np.arange(T)
    S = np.vstack([np.sin(2 * np.pi * t / 52), np.cos(2 * np.pi * t / 52), _ar1(rng, 1, T, 0.7)])
    G, M = _ar1(rng, 2, T, 0.5), _ar1(rng, 2, T, 0.5)
    z = np.repeat(np.arange(k), n // k)
    load = lambda d: rng.normal(0, 1.5, (k, d))[z] + rng.normal(0, spread, (n, d))
    lt, lr, ls, lg = load(3), load(3), load(3), load(2)
    lm = rng.normal(0, mask * 1.5, (n, 2))
    temp = lt @ S + 0.5 * rng.standard_normal((n, T)) + rng.normal(15, 5, (n, 1))
    rain = lr @ S + 0.5 * rng.standard_normal((n, T)) + rng.normal(3, 1, (n, 1))
    sales = ls @ S + lg @ G + lm @ M + rng.standard_normal((n, T)) + rng.normal(100, 20, (n, 1))
    X = np.stack([sales, temp, rain], axis=2)
    return X[:, :TD], X[:, TD:], z


def prepare(XD, XH, w):
    """Each series centred per market (in its own window), scaled to sales' pooled design-window sd and by the
    square root of its weight (sales 1, the covariates ``w`` each). Returns the design and held-out arrays."""
    if w < 0:
        raise ValueError("a covariate weight must be nonnegative")
    CD = XD - XD.mean(axis=1, keepdims=True)
    CH = XH - XH.mean(axis=1, keepdims=True)
    sd = CD.reshape(-1, CD.shape[2]).std(axis=0)
    if np.any(sd <= 0):
        raise ValueError("a series is constant over the design window")
    wv = np.array([1.0] + [float(w)] * (CD.shape[2] - 1))
    f = np.sqrt(wv) * sd[0] / sd
    return CD * f, CH * f


def stack(C):
    """Markets x (series x weeks): each series' block in turn along time."""
    return np.ascontiguousarray(C.transpose(0, 2, 1).reshape(C.shape[0], -1))


def gap_cost(Y, side_a, side_b):
    """The squared norm of the level-removed gap of the halves' mean paths."""
    d = Y[list(side_a)].mean(axis=0) - Y[list(side_b)].mean(axis=0)
    d = d - d.mean()
    return float(d @ d)


def stacked_cost(C, side_a, side_b):
    """The stacked rows' cost of one split, and the per-series sum it equals."""
    whole = gap_cost(stack(C), side_a, side_b)
    parts = sum(gap_cost(C[:, :, v], side_a, side_b) for v in range(C.shape[2]))
    return whole, parts


def design_cost(Y, groups):
    return math.fsum(gap_cost(Y, g["side_a"], g["side_b"]) for g in groups)


def same_community(groups, z):
    """The share of groups whose markets all share a community."""
    if not groups:
        raise ValueError("no groups")
    return sum(len({int(z[u]) for u in g["members"]}) == 1 for g in groups) / len(groups)


def balanced_halves(groups, z):
    """The share of groups whose two halves hold the same communities, counted with multiplicity: each treated
    market has a control market from its own climate."""
    if not groups:
        raise ValueError("no groups")
    key = lambda side: sorted(int(z[u]) for u in side)
    return sum(key(g["side_a"]) == key(g["side_b"]) for g in groups) / len(groups)


# ---- the budget and minimax-regret arms -------------------------------------------------------------------------
#
# At 14 markets in 2 climate communities of 7 (the arms' own panel), every group of 2 to 4 markets is
# enumerated with each of its splits into halves of 1 or 2 (4,186 columns; 71,631 at 28 markets, where the
# budget MIP over every column ran past 9 minutes on one seed), each column with its sales cost and its weather
# cost (temperature and rainfall stacked, each scaled to sales). The design is an exact cover of the markets by
# columns, solved as a MIP (scipy's milp, HiGHS, relative gap 0) after reduced-cost fixing against an incumbent
# (``_fixed_milp``). The combined cost at weather weight w is kpi + w * weather, the stacked cost ``prepare``
# gives at that weight.
#
# Budget arm: the least weather cost among designs whose sales cost is at most (1 + eps) z_K, z_K the sales-only
# optimum (an epsilon-constraint). Minimax-regret arm: the design minimising max(kpi / z_K, combined / z_C) - 1,
# z_C the combined optimum, so its relative shortfall under either scenario (weather irrelevant, weather
# weighted at w) is as small as it can be for both at once.


def _sides(side):
    """The halves ``side`` (lists of one or two markets) as an int64 array of two columns, a missing second
    market -1."""
    out = np.full((len(side), 2), -1, np.int64)
    out[:, 0] = np.fromiter((s[0] for s in side), np.int64, len(side))
    out[:, 1] = np.fromiter((s[1] if len(s) > 1 else -1 for s in side), np.int64, len(side))
    return out


@njit(cache=False, nogil=True)
def _gap_costs(Y, A, B):  # pragma: no cover - compiled; checked against gap_cost through column_table
    """``gap_cost`` of every row of the halves ``A`` and ``B`` (``_sides`` arrays) on the rows ``Y``: the gap of
    the halves' mean paths, its mean taken off in a second pass, and the squares of what is left summed, the
    order ``gap_cost`` computes in. It differs from ``gap_cost`` by the rounding of the two sums alone (numpy
    adds in pairs and its dot product in blocks; this adds in order)."""
    m, T = A.shape[0], Y.shape[1]
    out = np.empty(m)
    d = np.empty(T)
    for j in range(m):
        total = 0.0
        for t in range(T):
            a = Y[A[j, 0], t]
            if A[j, 1] >= 0:
                a = (a + Y[A[j, 1], t]) / 2.0
            b = Y[B[j, 0], t]
            if B[j, 1] >= 0:
                b = (b + Y[B[j, 1], t]) / 2.0
            d[t] = a - b
            total += d[t]
        level = total / T
        cost = 0.0
        for t in range(T):
            e = d[t] - level
            cost += e * e
        out[j] = cost
    return out


def column_table(S, W):
    """Every group of 2 to 4 of the markets with each split into halves of 1 or 2 markets: ``members``,
    ``side_a``, ``side_b`` (lists) and the ``kpi`` and ``weather`` costs (arrays) of each split, from the sales
    rows ``S`` and the weather rows ``W``. The costs come from one compiled pass over the splits (``_gap_costs``;
    at 40 markets 0.18 s against 7.4 s for a ``gap_cost`` call a split, the two agreeing to 2e-15 relative)."""
    from itertools import combinations
    S, W = np.ascontiguousarray(S, float), np.ascontiguousarray(W, float)
    if S.shape[0] != W.shape[0]:
        raise ValueError("the sales and weather rows must cover the same markets")
    n = S.shape[0]
    members, side_a, side_b = [], [], []
    for m in combinations(range(n), 2):
        members.append(list(m)); side_a.append([m[0]]); side_b.append([m[1]])
    for m in combinations(range(n), 3):
        for k in range(3):
            members.append(list(m)); side_a.append([m[k]]); side_b.append([u for u in m if u != m[k]])
    for m in combinations(range(n), 4):
        for k in (1, 2, 3):
            a = [m[0], m[k]]
            members.append(list(m)); side_a.append(a); side_b.append([u for u in m if u not in a])
    A, B = _sides(side_a), _sides(side_b)
    return {"n": n, "members": members, "side_a": side_a, "side_b": side_b, "kpi": _gap_costs(S, A, B),
            "weather": _gap_costs(W, A, B)}


def pareto_columns(table):
    """The table without the splits that another split of the same group beats on one cost and ties or beats on
    the other, and with one of any splits whose two costs are identical (the first). Every arm here minimises
    a cost that rises with both the sales and the weather cost of the chosen splits, under constraints that do
    too, so swapping a dropped split for the split that beats it never loses: the pruned table has the same
    optimum for each arm. ``source`` maps each kept column to its index in ``table``."""
    m = len(table["members"])
    if m == 0:
        raise ValueError("the table has no columns")
    kpi, wea = np.asarray(table["kpi"], float), np.asarray(table["weather"], float)
    groups = {}
    for j, mem in enumerate(table["members"]):
        groups.setdefault(tuple(mem), []).append(j)
    keep = []
    for js in groups.values():
        for j in js:
            beaten = any(kpi[i] <= kpi[j] and wea[i] <= wea[j] and (kpi[i] < kpi[j] or wea[i] < wea[j] or i < j)
                         for i in js if i != j)
            if not beaten:
                keep.append(j)
    keep.sort()
    return {"n": table["n"], "source": keep, "members": [table["members"][j] for j in keep],
            "side_a": [table["side_a"][j] for j in keep], "side_b": [table["side_b"][j] for j in keep],
            "kpi": kpi[keep], "weather": wea[keep]}


def _cover_matrix(table):
    from scipy.sparse import csc_matrix
    rows = [u for m in table["members"] for u in m]
    cols = [j for j, m in enumerate(table["members"]) for _ in m]
    return csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(table["n"], len(table["members"])))


def _milp(c, A_eq, extra=None, ncols=None, none_if_infeasible=False):
    """Minimise c @ v over binary column choices (plus any continuous tail of ``c`` past ``ncols``) with each
    market covered once and the ``extra`` rows (A, upper bounds) held. With ``none_if_infeasible``, a problem
    with no feasible cover returns (None, result)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import hstack, csc_matrix
    nv = c.size
    ncols = nv if ncols is None else ncols
    A = A_eq if nv == ncols else hstack([A_eq, csc_matrix((A_eq.shape[0], nv - ncols))]).tocsc()
    cons = [LinearConstraint(A, 1, 1)]
    if extra is not None:
        cons.append(LinearConstraint(extra[0], -np.inf, extra[1]))
    integrality = np.r_[np.ones(ncols), np.zeros(nv - ncols)]
    upper = np.r_[np.ones(ncols), np.full(nv - ncols, np.inf)]
    res = milp(c, constraints=cons, integrality=integrality, bounds=Bounds(0, upper),
               options={"mip_rel_gap": 0.0})
    if none_if_infeasible and res.status == 2:
        return None, res
    if not res.success:
        raise RuntimeError(f"the cover MIP failed: {res.message}")
    picked = [j for j in range(ncols) if res.x[j] > 0.5]
    return picked, res


def _fixed_milp(c, A_eq, extra, ncols, incumbent, info, none_if_above=False):
    """``_milp`` after reduced-cost fixing: the LP relaxation over every column gives the bound L and each
    column's reduced cost d_j; a cover using column j costs at least L + d_j, so a column with
    d_j > incumbent - L cannot be in a cover better than the incumbent and is left out of the MIP. Raises when the
    incumbent lies below L, since no cover attains it. With ``none_if_above``, the incumbent is a cutoff no known
    cover need attain: an infeasible LP, an L above the cutoff, or no feasible cover among the kept columns
    returns None. Records the columns kept in ``info``."""
    from scipy.optimize import linprog
    from scipy.sparse import hstack, csc_matrix
    nv = c.size
    A = A_eq if nv == ncols else hstack([A_eq, csc_matrix((A_eq.shape[0], nv - ncols))]).tocsc()
    upper = np.r_[np.ones(ncols), np.full(nv - ncols, np.inf)]
    lp = linprog(c, A_ub=extra[0] if extra is not None else None, b_ub=extra[1] if extra is not None else None,
                 A_eq=A, b_eq=np.ones(A.shape[0]), bounds=np.c_[np.zeros(nv), upper], method="highs")
    if none_if_above and lp.status == 2:
        info["kept"], info["lp_bound"] = 0, np.inf
        return None, lp
    if not lp.success:
        raise RuntimeError(f"the cover LP failed: {lp.message}")
    L = float(lp.fun)
    tol = 1e-9 * max(1.0, abs(L), abs(incumbent))
    if none_if_above and incumbent < L:
        info["kept"], info["lp_bound"] = 0, L
        return None, lp
    if incumbent < L - tol:
        raise ValueError(f"the incumbent {incumbent} lies below the LP bound {L}")
    d = c - A.T @ lp.eqlin.marginals
    if extra is not None:
        d = d - extra[0].T @ lp.ineqlin.marginals
    keep = np.flatnonzero(np.asarray(d[:ncols]).ravel() <= incumbent - L + tol)
    info["kept"], info["lp_bound"] = int(keep.size), L
    sub = np.r_[keep, np.arange(ncols, nv)]
    sub_extra = None if extra is None else (csc_matrix(extra[0])[:, sub], extra[1])
    picked, res = _milp(c[sub], A_eq[:, keep], sub_extra, ncols=keep.size, none_if_infeasible=none_if_above)
    if picked is None:
        return None, res
    return [int(keep[j]) for j in picked], res


def solve_cover(table, cost):
    """The exact cover of least total ``cost``, and that total."""
    cost = np.asarray(cost, float)
    picked, _ = _milp(cost, _cover_matrix(table))
    return picked, float(sum(cost[j] for j in picked))


def budget_design(table, z_kpi, eps, incumbent=None, info=None):
    """The least weather cost among exact covers whose sales cost is at most (1 + eps) z_kpi. With an
    ``incumbent`` (the weather cost of a cover inside the budget), columns are fixed out by reduced cost first."""
    if eps < 0:
        raise ValueError("the sales budget's tolerance must be nonnegative")
    from scipy.sparse import csr_matrix
    cap = (1 + eps) * z_kpi * (1 + 1e-12) + 1e-12
    extra = (csr_matrix(table["kpi"][None, :]), np.array([cap]))
    if incumbent is None:
        picked, _ = _milp(table["weather"], _cover_matrix(table), extra=extra)
    else:
        m = len(table["members"])
        picked, _ = _fixed_milp(table["weather"], _cover_matrix(table), extra, m, incumbent,
                                info if info is not None else {})
    return picked


def minimax_design(table, w, z_kpi, z_comb, incumbent=None, info=None):
    """The exact cover minimising max(sales cost / z_kpi, combined cost / z_comb) - 1, the combined cost being
    sales plus ``w`` times weather; returns the cover and that regret."""
    from scipy.sparse import csr_matrix
    m = len(table["members"])
    comb = table["kpi"] + w * table["weather"]
    c = np.r_[np.zeros(m), 1.0]
    A = csr_matrix(np.vstack([np.r_[table["kpi"] / z_kpi, -1.0], np.r_[comb / z_comb, -1.0]]))
    if incumbent is None:
        picked, _ = _milp(c, _cover_matrix(table), extra=(A, np.array([1.0, 1.0])), ncols=m)
    else:
        picked, _ = _fixed_milp(c, _cover_matrix(table), (A, np.array([1.0, 1.0])), m, incumbent,
                                info if info is not None else {})
    k, cc = sum(table["kpi"][j] for j in picked), sum(comb[j] for j in picked)
    return picked, max(k / z_kpi, cc / z_comb) - 1.0



def capped_design(table, objective, cap_cost, cap, cutoff=None, info=None):
    """The exact cover of least ``objective`` among those whose ``cap_cost`` is at most ``cap``, or None when
    there is none. With a ``cutoff``, columns are fixed out by reduced cost against it first, and None also
    means no cover under the cap has an objective at most the cutoff."""
    from scipy.sparse import csr_matrix
    objective = np.asarray(objective, float)
    extra = (csr_matrix(np.asarray(cap_cost, float)[None, :]), np.array([cap]))
    if cutoff is None:
        picked, _ = _milp(objective, _cover_matrix(table), extra=extra, none_if_infeasible=True)
        return picked
    picked, _ = _fixed_milp(objective, _cover_matrix(table), extra, len(table["members"]), cutoff,
                            info if info is not None else {}, none_if_above=True)
    if picked is None or sum(objective[j] for j in picked) > cutoff:
        return None
    return picked


def minimax_descent(table, w, z_kpi, z_comb, start, info=None, rel=1e-6):
    """The minimax-regret cover of ``minimax_design``, found as a descent over capped problems instead of one MIP
    over the regret rows. With t the regret of the best cover so far, a cover of smaller regret has sales cost
    below (1 + t) z_kpi and combined cost below (1 + t) z_comb; the least combined cost under that sales cap
    either beats (1 + t) z_comb, giving a cover of smaller regret, or does not, which proves the best cover so far
    optimal, up to the relative ``rel`` by which caps and cutoffs are shrunk. ``rel`` sits above the MIP's
    feasibility tolerance (about 1e-7 absolute): at 1e-9 a step returns the cover it was meant to exclude. A
    step whose cover does not lower the regret raises, since by construction it must. Each step's MIP
    fixes columns against its cutoff, so its bound is the strong one of a budget problem. Records the steps and
    the columns kept at each in ``info``; returns the cover and its regret."""
    start = [int(j) for j in start]
    if sorted(u for j in start for u in table["members"][j]) != list(range(table["n"])):
        raise ValueError("the start design is not an exact cover of the markets")
    kpi = np.asarray(table["kpi"], float)
    comb = kpi + w * np.asarray(table["weather"], float)
    reg = lambda p: max(sum(kpi[j] for j in p) / z_kpi, sum(comb[j] for j in p) / z_comb) - 1.0
    best, t = start, reg(start)
    info = info if info is not None else {}
    info["steps"], info["kept"] = 0, []
    while True:
        step = {}
        y = capped_design(table, comb, kpi, (1 + t) * z_kpi * (1 - rel), cutoff=(1 + t) * z_comb * (1 - rel),
                          info=step)
        info["steps"] += 1
        info["kept"].append(step["kept"])
        if y is None:
            return best, t
        if reg(y) >= t:
            raise RuntimeError(f"a descent step did not lower the regret ({reg(y)} from {t}); the cap's margin "
                               "lies inside the MIP's tolerance")
        best, t = y, reg(y)

class OverCap(ValueError):
    """No exact cover keeps its sales cost within the cap."""


def _lagrangian(sub, cap, max_steps, trace=None):
    """The envelope search shared by the two Lagrangian solvers. ``sub(mu)`` returns the exact cover it found of
    least weather + mu sales as (design, weather, sales, lower), ``lower`` a certified lower bound on that least
    cost (the cover's own cost when the solve proved it optimal); ``sub(None)`` does the same for the cover of
    least sales cost. The lines of the covers found steer the search, and each g(mu) is taken from ``lower``,
    so the bound holds when a solve stops short of its proof. A step that finds no line below the crossing ends
    the search. ``certified`` is whether every solve proved its cover optimal. ``lo`` and ``hi`` are the last
    covers over and under the cap whose lines cross at the bound (``hi`` None when the weather optimum fits).
    ``trace``, when given, receives one dict per step: its mu, the crossing's line, the cover's weather and
    sales, its certified lower bound, g(mu) and the best bound so far."""
    lo, W_lo, K_lo, lower = sub(0.0)
    certified = lower >= W_lo
    if K_lo <= cap:
        return {"bound": lower, "mu": 0.0, "incumbent": lo, "incumbent_weather": W_lo, "subproblems": 1,
                "certified": certified, "lo": lo, "hi": None}
    hi, W_hi, K_hi, _ = sub(None)
    if K_hi > cap:
        raise OverCap(f"no cover keeps its sales cost within the cap {cap} (the least is {K_hi})")
    best, W_best, bound, mu_best, n = hi, W_hi, lower, 0.0, 2
    for _ in range(max_steps):
        mu = (W_hi - W_lo) / (K_lo - K_hi)
        line = W_lo + mu * (K_lo - cap)
        x, W_x, K_x, lower = sub(mu)
        n += 1
        certified = certified and lower >= W_x + mu * K_x
        g = lower - mu * cap
        if g > bound:
            bound, mu_best = g, mu
        if trace is not None:
            trace({"event": "step", "step": n - 2, "mu": mu, "line": line, "weather": W_x, "sales": K_x,
                   "lower": lower, "g": g, "bound": bound, "cap": cap})
        if K_x <= cap and W_x < W_best:
            best, W_best = x, W_x
        if W_x + mu * (K_x - cap) >= line - 1e-12 * max(1.0, abs(line), mu * abs(cap)):
            return {"bound": bound, "mu": mu_best, "incumbent": best, "incumbent_weather": W_best,
                    "subproblems": n, "certified": certified, "lo": lo, "hi": hi}
        if K_x <= cap:
            hi, W_hi, K_hi = x, W_x, K_x
        else:
            lo, W_lo, K_lo = x, W_x, K_x
    raise RuntimeError(f"the Lagrangian envelope did not close in {max_steps} subproblems")  # pragma: no cover - each step adds a line below the crossing, and the lines are finite


def lagrangian_budget(table, cap, max_steps=200):
    """The Lagrangian bound of the budget arm, min weather s.t. sales <= ``cap`` over exact covers, with the
    sales row moved into the objective: g(mu) = min over covers of weather + mu (sales - cap), for mu >= 0, is a
    lower bound for every mu, and its maximum is at least the LP bound, since each g(mu) is an exact-cover
    problem solved over integers. g is the lower envelope of one line per cover, so it is maximised by
    intersecting the lines of the best cover over the cap (lo) and under it (hi) and solving at the crossing,
    until the crossing's cover lies on both lines: a cutting-plane method over one multiplier, the column
    generation of Dantzig and Wolfe with one linking row (Conforti, Cornuejols and Zambelli, "Integer
    Programming", 2014, Corollary 8.3, p. 323, piecewise linearity, stated there for the maximisation form, and
    section 8.2, p. 335, pricing as the Lagrangian subproblem). The covers met
    on the way that keep within the cap are incumbents. Each subproblem here is the column table's exact-cover
    MIP. Returns the bound, its mu, the best incumbent (column indices) and its weather cost, and the number of
    exact-cover subproblems solved."""
    kpi, wea = np.asarray(table["kpi"], float), np.asarray(table["weather"], float)

    def sub(mu):
        p = solve_cover(table, kpi if mu is None else wea + mu * kpi)[0]
        W_p, K_p = float(sum(wea[j] for j in p)), float(sum(kpi[j] for j in p))
        return p, W_p, K_p, K_p if mu is None else W_p + mu * K_p
    return _lagrangian(sub, cap, max_steps)


def rows_sub(S, W, cache, solved, trace=None):
    """The subproblem of ``lagrangian_budget_rows``: ``sub(mu)`` solves the stacked rows [sqrt(mu) S, W] (S alone
    for None) with the library's exact search and returns (groups, weather, sales, lower), keeping each solve in
    ``cache`` by its mu and counting the solves in ``solved[0]``. ``sub(mu, start)`` hands the library the cover
    ``start`` (a list of groups) as its start design, which changes the search's work and not its proved optimum.
    ``trace``, when given, receives one dict per solve: mu, the library's status, search nodes and dual bound, the
    seconds, the cover's costs, its lower bound, and ``start_value``, the start's cost at mu (None without one)."""
    import time
    from mlsynth.utils.pangeo_helpers import columns
    S, W = np.asarray(S, float), np.asarray(W, float)
    if S.shape[0] != W.shape[0]:
        raise ValueError("the sales and weather rows must cover the same markets")
    S = S - S.mean(axis=1, keepdims=True)
    W = W - W.mean(axis=1, keepdims=True)
    idx = np.arange(S.shape[0])

    def cost(g, mu):
        return design_cost(S, g) if mu is None else design_cost(W, g) + mu * design_cost(S, g)

    def sub(mu, start=None):
        key = None if mu is None else float(mu)
        if key not in cache:
            Y = S if mu is None else (W if mu == 0.0 else np.hstack([np.sqrt(mu) * S, W]))
            if trace is not None:
                trace({"event": "solve_start", "mu": key, "markets": int(Y.shape[0]), "periods": int(Y.shape[1])})
            t0 = time.perf_counter()
            given = {} if start is None else {"start": start}
            g, diag = columns.solve_exact(idx, np.ascontiguousarray(Y), Q, verbose=trace is not None, **given)
            seconds = time.perf_counter() - t0
            W_g, K_g = design_cost(W, g), design_cost(S, g)
            value = K_g if mu is None else W_g + mu * K_g
            proved = diag.get("status") == "optimal"
            cache[key] = (g, W_g, K_g, value if proved else min(value, float(diag.get("dual_bound", value))))
            solved[0] += 1
            if trace is not None:
                trace({"event": "solve", "mu": key, "status": diag.get("status"), "proved": proved,
                       "search_nodes": diag.get("search_nodes"), "dual_bound": diag.get("dual_bound"),
                       "seconds": seconds, "weather": W_g, "sales": K_g, "value": value, "lower": cache[key][3],
                       "groups": [sorted(int(u) for u in x["members"]) for x in g],
                       "start_value": None if start is None else cost(start, key)})
        return cache[key]
    return sub


def lagrangian_budget_rows(S, W, cap, max_steps=200, cache=None):
    """``lagrangian_budget`` with each subproblem solved by the library's exact search (Q = 2) on the stacked
    rows [sqrt(mu) S, W], whose cost is weather + mu sales, instead of a MIP over the column table. The library
    fits one level per stacked row, and each gap cost here fits one per block, so each block is centred per
    market first: centring leaves every gap cost unchanged (each removes its level) and makes the stacked
    row's fitted level zero, so the stacked cost is the weighted sum. Each solve's certified lower bound is the
    design's own cost when the search proved it optimal, and the library's ``dual_bound`` otherwise (below the
    design's cost when its proof stops at a node limit; on a proved design it can sit a rounding error below the
    cost recomputed here, which would read as an unproved solve). A ``cache`` dict
    shared across calls on the same rows keeps every solve by its mu, so caps on one panel share them;
    ``solved`` counts the solves this call made. The incumbent is a list of groups."""
    cache = {} if cache is None else cache
    solved = [0]
    sub = rows_sub(S, W, cache, solved)
    out = _lagrangian(sub, cap, max_steps)
    out["solved"] = solved[0]
    return out

EPS = (0.0, 0.01, 0.02, 0.05, 0.10)


N_FRONTIER, K_FRONTIER = 14, 2


def run_frontier(seed, log):  # pragma: no cover - the study run itself, measured by its log
    from mlsynth.utils.pangeo_helpers import columns
    n = N_FRONTIER
    XD, XH, z = panel(seed, n=n, k=K_FRONTIER)
    CD, CH = prepare(XD, XH, 1.0)
    t0 = time.perf_counter()
    full = column_table(CD[:, :, 0], stack(CD[:, :, 1:]))
    table = pareto_columns(full)
    t_table = time.perf_counter() - t0
    pick_K, zK = solve_cover(table, table["kpi"])
    ref = columns.solve_exact(np.arange(n), CD[:, :, 0].copy(), Q)[0]
    z_lib = design_cost(CD[:, :, 0], ref)

    def score(picked, arm, **extra):
        groups = [{"members": table["members"][j], "side_a": table["side_a"][j], "side_b": table["side_b"][j]}
                  for j in picked]
        log(seed=seed, arm=arm, n=n, columns=len(table["members"]), columns_full=len(full["members"]),
            in_sales_ratio=sum(table["kpi"][j] for j in picked) / zK,
            in_weather=sum(table["weather"][j] for j in picked),
            out_sales=design_cost(CH[:, :, 0], groups), out_temperature=design_cost(CH[:, :, 1], groups),
            out_rainfall=design_cost(CH[:, :, 2], groups), balanced=balanced_halves(groups, z),
            same_community=same_community(groups, z), z_kpi=zK, z_library=z_lib, table_seconds=t_table, **extra)

    score(pick_K, "sales")
    U_weather = sum(table["weather"][j] for j in pick_K)
    for eps in EPS[1:]:
        info = {}
        t = time.perf_counter()
        picked = budget_design(table, zK, eps, incumbent=U_weather, info=info)
        score(picked, f"budget {eps:g}", seconds=time.perf_counter() - t, kept=info["kept"],
              lp_bound=info["lp_bound"])
        t = time.perf_counter()
        lag = lagrangian_budget(table, (1 + eps) * zK * (1 + 1e-12) + 1e-12)
        t_lag = time.perf_counter() - t
        info = {}
        t = time.perf_counter()
        picked = budget_design(table, zK, eps, incumbent=lag["incumbent_weather"], info=info)
        score(picked, f"lagrange {eps:g}", seconds=time.perf_counter() - t, lagrange_seconds=t_lag,
              kept=info["kept"], lp_bound=info["lp_bound"], lagrange_bound=lag["bound"], mu=lag["mu"],
              lagrange_incumbent=lag["incumbent_weather"], sales_incumbent=U_weather,
              subproblems=lag["subproblems"])
    for w in WEIGHTS[1:]:
        comb = table["kpi"] + w * table["weather"]
        pick_C, zC = solve_cover(table, comb)
        score(pick_C, f"blend {w:g}")
        reg = lambda p: max(sum(table["kpi"][j] for j in p) / zK, sum(comb[j] for j in p) / zC) - 1
        info = {}
        t = time.perf_counter()
        picked, regret = minimax_design(table, w, zK, zC, incumbent=min(reg(pick_K), reg(pick_C)), info=info)
        score(picked, f"minimax {w:g}", regret=regret, seconds=time.perf_counter() - t, kept=info["kept"],
              regret_sales_design=reg(pick_K), regret_blend_design=reg(pick_C))
        info = {}
        t = time.perf_counter()
        start = pick_K if reg(pick_K) <= reg(pick_C) else pick_C
        picked, regret = minimax_descent(table, w, zK, zC, start, info=info)
        score(picked, f"descent {w:g}", regret=regret, seconds=time.perf_counter() - t, steps=info["steps"],
              kept=max(info["kept"]), kept_steps=info["kept"])


def summarize_frontier(path):  # pragma: no cover - prints the study's table
    recs = [json.loads(line) for line in open(path) if line.strip()]
    gm = lambda v: math.exp(sum(math.log(a) for a in v) / len(v))
    base = {r["seed"]: r for r in recs if r["arm"] == "sales"}
    arms = list(dict.fromkeys(r["arm"] for r in recs))
    gap = max(abs(r["z_kpi"] - r["z_library"]) / r["z_library"] for r in base.values())
    print(f"{len(base)} seeds; sales-only MIP optimum against the library's exact design: largest relative "
          f"difference {gap:.1e}")
    print()
    print("| arm | in-sample sales | in-sample weather | held-out sales | held-out temperature | held-out rainfall | "
          "halves from the same communities | regret |")
    print("|---|---|---|---|---|---|---|---|")
    for arm in arms:
        rs = [r for r in recs if r["arm"] == arm]
        rat = lambda k: gm([r[k] / base[r["seed"]][k] for r in rs])
        reg = f"{np.mean([r['regret'] for r in rs]):.3f}" if "regret" in rs[0] else ""
        print(f"| {arm} | {gm([r['in_sales_ratio'] for r in rs]):.3f} | {rat('in_weather'):.3f} | "
              f"{rat('out_sales'):.3f} | {rat('out_temperature'):.3f} | {rat('out_rainfall'):.3f} | "
              f"{np.mean([r['balanced'] for r in rs]):.2f} | {reg} |")


def run(seed, log):  # pragma: no cover - the study run itself, measured by its log
    from mlsynth.utils.pangeo_helpers import columns
    XD, XH, z = panel(seed)
    sales_D, sales_H = prepare(XD, XH, 0.0)
    _, ref_H = prepare(XD, XH, 1.0)  # held-out series at equal weight, for the weather costs
    base = None
    for w in WEIGHTS:
        CD, _ = prepare(XD, XH, w)
        t = time.perf_counter()
        groups, d = columns.solve_exact(np.arange(N), stack(CD), Q)
        secs = time.perf_counter() - t
        costs = dict(in_sales=design_cost(sales_D[:, :, 0], groups), out_sales=design_cost(sales_H[:, :, 0], groups),
                     out_temperature=design_cost(ref_H[:, :, 1], groups),
                     out_rainfall=design_cost(ref_H[:, :, 2], groups))
        if base is None:
            base = costs
        log(seed=seed, w=w, status=str(d.get("status")), groups=len(groups), seconds=secs,
            same_community=same_community(groups, z), balanced=balanced_halves(groups, z), **costs,
            **{f"{k}_ratio": costs[k] / base[k] for k in costs})


def summarize(path):  # pragma: no cover - prints the study's table
    recs = [json.loads(line) for line in open(path) if line.strip()]
    gm = lambda v: math.exp(sum(math.log(a) for a in v) / len(v))
    seeds = sorted({r["seed"] for r in recs})
    print(f"{len(seeds)} seeds, {N} markets in {K} climate communities, Q = {Q}")
    print()
    print("| weather weight w | halves from the same communities | groups in one community | in-sample sales | held-out sales | held-out temperature | "
          "held-out rainfall | lower held-out sales | seconds |")
    print("|---|---|---|---|---|---|---|---|---|")
    for w in WEIGHTS:
        rs = [r for r in recs if r["w"] == w]
        lower = sum(r["out_sales_ratio"] < 1 - 1e-9 for r in rs)
        print(f"| {w} | {np.mean([r['balanced'] for r in rs]):.2f} | {np.mean([r['same_community'] for r in rs]):.2f} | {gm([r['in_sales_ratio'] for r in rs]):.3f} | "
              f"{gm([r['out_sales_ratio'] for r in rs]):.3f} | {gm([r['out_temperature_ratio'] for r in rs]):.3f} | "
              f"{gm([r['out_rainfall_ratio'] for r in rs]):.3f} | {lower} of {len(rs)} | "
              f"{np.mean([r['seconds'] for r in rs]):.1f} |")


def run_lagrange(seed, log, n=N_FRONTIER, k=K_FRONTIER):  # pragma: no cover - the study run itself, measured by its log
    """The budget arm's Lagrangian bound with each subproblem on the library's exact search, on the frontier's
    panels (compared with the MIP-backed run, ``l*.jsonl``, by seed and eps) or, with ``n`` = N, the 28-market
    panels, where the proved gap between the incumbent and the bound stands in for the optimum."""
    from mlsynth.utils.pangeo_helpers import columns
    XD, XH, z = panel(seed, n=n, k=k)
    CD, CH = prepare(XD, XH, 1.0)
    S, Wr = CD[:, :, 0], stack(CD[:, :, 1:])
    columns.solve_exact(np.arange(n), np.ascontiguousarray(S), Q)  # compile outside the timing
    zK = design_cost(S, columns.solve_exact(np.arange(n), np.ascontiguousarray(S), Q)[0])
    cache = {}
    for eps in EPS[1:]:
        t = time.perf_counter()
        lag = lagrangian_budget_rows(S, Wr, (1 + eps) * zK * (1 + 1e-12) + 1e-12, cache=cache)
        groups = lag["incumbent"]
        log(seed=seed, arm=f"lagrange rows {eps:g}", n=n, seconds=time.perf_counter() - t, bound=lag["bound"],
            mu=lag["mu"], incumbent_weather=lag["incumbent_weather"], subproblems=lag["subproblems"], z_kpi=zK,
            solved=lag["solved"], certified=lag["certified"],
            gap=(lag["incumbent_weather"] - lag["bound"]) / lag["incumbent_weather"],
            in_sales_ratio=design_cost(S, groups) / zK, out_sales=design_cost(CH[:, :, 0], groups),
            out_temperature=design_cost(CH[:, :, 1], groups), out_rainfall=design_cost(CH[:, :, 2], groups))


def main(argv):  # pragma: no cover - entry point
    sys.path.insert(0, argv[0])
    if argv[1] == "--summary":
        summarize(argv[2])
        return
    if argv[1] == "--frontier-summary":
        summarize_frontier(argv[2])
        return
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        import os
        os.environ.setdefault(v, "1")
    mode = argv[1] if argv[1] in ("--frontier", "--lagrange", "--lagrange28") else None
    if mode:
        argv = argv[1:]
    runner = {"--frontier": run_frontier, "--lagrange": run_lagrange, None: run,
              "--lagrange28": lambda seed, log: run_lagrange(seed, log, n=N, k=K)}[mode]
    out, first, count = argv[1], int(argv[2]), int(argv[3])
    fh = open(out, "a", buffering=1)
    for seed in range(first, first + count):
        runner(seed, lambda **kw: fh.write(json.dumps(kw) + "\n"))
        sys.stderr.write(f"seed {seed}\n")
        sys.stderr.flush()


if __name__ == "__main__":  # pragma: no cover - entry point
    main(sys.argv[1:])
