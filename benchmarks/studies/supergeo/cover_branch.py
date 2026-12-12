"""Ryan--Foster branching on the budget arm's side-constrained exact cover.

The budget arm is min weather s.t. sales <= cap over exact covers of the markets by groups. The Lagrangian
envelope of ``covariate_paths._lagrangian`` bounds it from below, and on the 28-market panels whose subproblems
all prove, the gap left is the duality gap of the one sales row (up to 51%). This module closes that gap by
branch and bound over the envelope, branching as Ryan and Foster ("An integer programming approach to
scheduling", 1981, p. 269 for the set-partitioning form, p. 279 for the branch) do on set-partitioning
problems: two markets u, v either share a group ("together": no group holds exactly one of them) or do not
("apart": no group holds both). Every exact cover falls in exactly one child. The envelope's maximum is a mix of
the lines of its two crossing covers, and a branch that keeps neither child holding both moves it. Here a
column is a group with one split into halves, so two different covers can be one partition split two ways;
they then disagree on whether some pair of a shared group sits in one half, and the branch is on that:
"same" (u and v share a group and a half) or "notsame" (they do not share a half). Both crossing covers at a
node obey its constraints, so they agree on every pair already branched on in that sense, and a path is at
most n (n - 1) deep.

A node's constraints reach the subproblem as blocked groups, which the subproblem prices out of every cover
that has another choice: ``table_sub`` drops them from the column table, and ``blocking`` gives them the
library's blocked cost (``columns.blocked_cost``, the cost the ``borders`` option gives a group with no
admissible split) by wrapping ``columns.score_columns``, which the exact search calls once per solve. A cover
holding a blocked group means the node has none without, and the node is infeasible. The search is best first
on the parent's bound."""
import contextlib
import dataclasses
import heapq
import itertools
import math

import numpy as np

from benchmarks.studies.supergeo import covariate_paths as cp


class Infeasible(Exception):
    """No exact cover obeys the node's constraints."""


class Beaten(Exception):
    """No exact cover under the cap that obeys the node's constraints beats the incumbent."""


KINDS = ("together", "apart", "same", "notsame")


def members(g):
    """A group's markets."""
    return [int(u) for u in g["members"]]


def allowed(g, cons):
    """Whether a group (a dict with ``members``, ``side_a`` and ``side_b``) obeys every constraint (kind, u, v):
    "together", both or neither of u and v; "apart", not both; "same", both or neither, and when both, in one
    half; "notsame", not both in one half."""
    m, a = set(members(g)), set(int(u) for u in g["side_a"])
    for kind, u, v in cons:
        iu, iv = u in m, v in m
        one_half = iu and iv and ((u in a) == (v in a))
        if kind == "together":
            bad = iu != iv
        elif kind == "apart":
            bad = iu and iv
        elif kind == "same":
            bad = iu != iv or (iu and not one_half)
        elif kind == "notsame":
            bad = one_half
        else:
            raise ValueError(f"unknown constraint kind {kind!r}; expected one of {KINDS}")
        if bad:
            return False
    return True


def branch(a, b):
    """The two children's constraints of a branch that keeps design a in one child and b in the other: on the
    first pair (u, v), u < v, together in one design and apart in the other, ("together", u, v) and ("apart",
    u, v); when the designs are one partition, on the first pair of a shared group in one half of it in one
    design and not the other, ("same", u, v) and ("notsame", u, v)."""
    ga = {u: frozenset(members(g)) for g in a for u in members(g)}
    gb = {u: frozenset(members(g)) for g in b for u in members(g)}
    for u in sorted(ga):
        diff = ga[u] ^ gb.get(u, frozenset())
        if diff:
            v = min(diff)                           # every v in diff is above u: a smaller one would have shown first
            return ("together", u, v), ("apart", u, v)
    half_a = {u: frozenset(int(x) for x in g["side_a"]) for g in a for u in members(g)}
    half_b = {u: frozenset(int(x) for x in g["side_a"]) for g in b for u in members(g)}
    for u in sorted(ga):
        for v in sorted(ga[u]):
            if v > u and ((u in half_a[u]) == (v in half_a[u])) != ((u in half_b[u]) == (v in half_b[u])):
                return ("same", u, v), ("notsame", u, v)
    raise ValueError("the two designs are the same design")


def table_sub(table, cons, trace=None):
    """The subproblem of ``covariate_paths.lagrangian_budget`` over the column table's allowed columns: ``sub(mu)``
    returns (design, weather, sales, lower) for the cover of least weather + mu sales (sales alone for None), the
    design a list of groups with ``members``, ``side_a`` and ``side_b``; raises ``Infeasible`` when no cover of
    allowed columns exists. ``trace``, when given, receives one dict per solve, as ``covariate_paths.rows_sub``
    sends them (status "optimal": the MIP closes its gap)."""
    import time
    col = lambda j: {"members": list(table["members"][j]), "side_a": list(table["side_a"][j]),
                     "side_b": list(table["side_b"][j])}
    keep = [j for j in range(len(table["members"])) if allowed(col(j), cons)]
    if not keep:
        def none(mu):
            raise Infeasible("no group obeys the node's constraints")
        return none
    sub_t = {"n": table["n"], "members": [table["members"][j] for j in keep]}
    A = cp._cover_matrix(sub_t)
    kpi, wea = np.asarray(table["kpi"], float)[keep], np.asarray(table["weather"], float)[keep]

    def sub(mu):
        t0 = time.perf_counter()
        picked, _ = cp._milp(kpi if mu is None else wea + mu * kpi, A, none_if_infeasible=True)
        if picked is None:
            if trace is not None:
                trace({"event": "solve", "mu": mu, "status": "infeasible", "proved": True,
                       "seconds": time.perf_counter() - t0, "columns": len(keep)})
            raise Infeasible("no exact cover obeys the node's constraints")
        W_p, K_p = math.fsum(wea[j] for j in picked), math.fsum(kpi[j] for j in picked)
        value = K_p if mu is None else W_p + mu * K_p
        design = [col(keep[j]) for j in picked]
        if trace is not None:
            trace({"event": "solve", "mu": mu, "status": "optimal", "proved": True, "search_nodes": None,
                   "seconds": time.perf_counter() - t0, "weather": W_p, "sales": K_p, "value": value,
                   "lower": value, "columns": len(keep), "groups": [sorted(g["members"]) for g in design]})
        return design, W_p, K_p, value
    return sub


def _splits(pos, q):
    """Every split of the positions ``pos`` into two halves of 1 to q, each once (the first position in half A)."""
    pos = list(pos)
    rest = pos[1:]
    for r in range(0, len(rest) + 1):
        for extra in itertools.combinations(rest, r):
            A = [pos[0], *extra]
            B = [p for p in pos if p not in A]
            if 1 <= len(A) <= q and 1 <= len(B) <= q:
                yield A, B


def _fix(kpi, A, cap):
    """Reduced-cost fixing on the sales row over the columns of ``A`` (see ``budget_columns``): ``status``
    "infeasible" when no fractional cover exists, else the LP value ``lp`` (1'y), ``lower`` (1'y plus every
    negative reduced cost: a bound on every cover's sales for any duals, where 1'y alone holds only for dual
    feasible ones, and HiGHS's are feasible to its tolerance), the ``kept`` column positions and the rounding
    ``margin``."""
    from mlsynth.utils.pangeo_helpers.columns import _linprog
    m = kpi.size
    res = _linprog(kpi, A_eq=A, b_eq=np.ones(A.shape[0]), bounds=(0, 1), method="highs")
    if res.status == 2:
        return {"status": "infeasible", "kept": np.arange(0), "lp": np.inf, "margin": 0.0}
    if res.status != 0:  # pragma: no cover - the LP is bounded (0 <= x <= 1) and a failure is HiGHS's
        raise RuntimeError(f"the sales LP did not solve: {res.message}")
    if cap == np.inf:
        return {"status": "optimal", "kept": np.arange(m), "lp": float(res.fun), "lower": -np.inf, "margin": 0.0}
    y = np.asarray(res.eqlin.marginals, float)
    r = kpi - A.T @ y
    neg = np.minimum(r, 0.0)
    lp = float(y.sum())
    bound = lp + r + (neg.sum() - neg)
    margin = 1e-9 * (abs(cap) + float(np.abs(y).sum()) + float(np.abs(kpi).max()) + float(np.abs(neg).sum()))
    kept = np.flatnonzero((bound <= cap + margin) & (kpi <= cap + margin))
    return {"status": "optimal", "kept": kept, "lp": lp, "lower": lp + float(neg.sum()), "margin": margin}


def _check_cap(cap):
    if not (cap == cap) or cap < 0:
        raise ValueError("the budget cap must be a nonnegative number")


def budget_columns(table, cap):
    """The groups that can be in an exact cover whose sales cost is at most ``cap``: reduced-cost fixing on the
    sales row (Conforti, Cornuejols and Zambelli 2014, section 9.2, applied to the budget row in place of the
    objective). With y the duals of the cover rows in the sales-only LP and r = kpi - A'y, every cover p has sales
    cost 1'y + sum of r over p, so a group j with 1'y + r_j + (the negative r of the others) above the cap is in no
    such cover. Duals need not be optimal for this to hold, only finite; the bound is loosened by a rounding
    margin of 1e-9 of the magnitudes summed (a study margin, not a certified bound). Returns ``kept`` (ascending
    column indices), ``lp`` (the LP value 1'y) and ``margin``."""
    _check_cap(cap)
    kpi = np.asarray(table["kpi"], float)
    if cap == np.inf:
        return {"kept": np.arange(kpi.size), "lp": -np.inf, "margin": 0.0}
    out = _fix(kpi, cp._cover_matrix(table).tocsc(), cap)
    if out["status"] != "optimal":  # pragma: no cover - the table holds every pair, so the cover LP is feasible
        raise RuntimeError("the sales LP is infeasible")
    return {"kept": out["kept"], "lp": out["lp"], "margin": out["margin"]}


def _words(sets, n):
    """One row per set of markets: bit u % 64 of word u // 64 is set for each market u in it."""
    out = np.empty((len(sets), (int(n) + 63) // 64), np.uint64)
    for w in range(out.shape[1]):
        lo = 64 * w
        out[:, w] = [sum(1 << (int(u) - lo) for u in m if lo <= int(u) < lo + 64) for m in sets]
    return out


def _bits(table):
    """Each column's members and half A as bit masks over the markets (``_words``, 64 markets to a word, so
    the number of markets is not limited by a word), and its group as a sorted tuple, made once per table."""
    if "_bits" not in table:
        mem = _words(table["members"], table["n"])
        side = _words(table["side_a"], table["n"])
        keys = [tuple(sorted(int(u) for u in m)) for m in table["members"]]
        table["_bits"] = (mem, side, keys)
    return table["_bits"]


def _has(bits, u):
    """Whether market u is in each row of masks, as a boolean array."""
    u = int(u)
    return ((bits[:, u >> 6] >> np.uint64(u & 63)) & np.uint64(1)).astype(bool)


def _reach(bits, n):
    """Whether the rows of masks together hold every one of the n markets."""
    got = np.bitwise_or.reduce(bits, axis=0)
    return all(int(got[w]) == (1 << min(64, int(n) - 64 * w)) - 1 for w in range(got.size))


def allowed_mask(table, cons):
    """``allowed`` for every column of the table at once, as a boolean array."""
    mem, side, _ = _bits(table)
    ok = np.ones(mem.shape[0], bool)
    for kind, u, v in cons:
        iu, iv = _has(mem, u), _has(mem, v)
        au, av = _has(side, u), _has(side, v)
        one_half = iu & iv & (au == av)
        if kind == "together":
            bad = iu != iv
        elif kind == "apart":
            bad = iu & iv
        elif kind == "same":
            bad = (iu != iv) | (iu & ~one_half)
        elif kind == "notsame":
            bad = one_half
        else:
            raise ValueError(f"unknown constraint kind {kind!r}; expected one of {KINDS}")
        ok &= ~bad
    return ok


def _screen(table, cap, cons, groups=None, cut=None):
    """The screen's outcome as a dict (see ``screen``): ``outcome`` "infeasible", "over_cap", "beaten" or "open".

    With ``cut`` = (W, mu), mu >= 0 and W the incumbent's weather, the groups the sales row keeps are fixed again
    against the incumbent: every cover under the cap whose weather is below W has weather + mu sales at most
    W + mu cap, so reduced-cost fixing of that objective against that threshold (``_fix``) drops no group of
    such a cover, and a node whose LP bound is over it, or whose kept columns no longer reach every market,
    holds none ("beaten"). Weather and sales are nonnegative, so a column alone above the threshold is in no
    such cover. ``screen_kept_groups`` and ``cut_kept_groups`` count the groups before and after; ``cut_mu`` and
    ``cut_incumbent`` are None when no cut ran (no ``cut``, or an infinite W)."""
    import time
    t0 = time.perf_counter()
    _check_cap(cap)
    if cut is not None and not cut[1] >= 0:
        raise ValueError("the incumbent cut's multiplier must be a nonnegative number")
    mem, _, keys = _bits(table)
    mask = allowed_mask(table, cons)
    if groups is not None:
        mask &= np.fromiter((k in groups for k in keys), bool, len(keys))
    cols = np.flatnonzero(mask)
    out = {"columns": int(cols.size), "lp": None, "kept_groups": 0, "groups": set(), "screen_kept_groups": 0,
           "cut_kept_groups": 0, "cut_mu": None, "cut_incumbent": None}
    if cut is not None and cut[0] < np.inf:
        out.update(cut_mu=float(cut[1]), cut_incumbent=float(cut[0]))
    if not _reach(mem[cols], table["n"]):
        return {**out, "outcome": "infeasible", "seconds": time.perf_counter() - t0}
    A = cp._cover_matrix({"n": table["n"], "members": [table["members"][j] for j in cols]}).tocsc()
    fx = _fix(np.asarray(table["kpi"], float)[cols], A, cap)
    if fx["status"] == "infeasible":
        return {**out, "outcome": "infeasible", "seconds": time.perf_counter() - t0}
    kept = cols[fx["kept"]]
    out.update(lp=fx["lp"], lower=fx["lower"], margin=fx["margin"])
    if fx["lower"] > cap + fx["margin"] or not _reach(mem[kept], table["n"]):
        return {**out, "outcome": "over_cap", "seconds": time.perf_counter() - t0}
    out.update(screen_kept_groups=len({keys[j] for j in kept}))
    if out["cut_mu"] is not None:
        W_c, mu = out["cut_incumbent"], out["cut_mu"]
        cost = np.asarray(table["weather"], float)[kept] + mu * np.asarray(table["kpi"], float)[kept]
        Ak = cp._cover_matrix({"n": table["n"], "members": [table["members"][j] for j in kept]}).tocsc()
        fc = _fix(cost, Ak, W_c + mu * cap)
        if fc["status"] == "infeasible":  # pragma: no cover - the sales LP over these columns was feasible, and the cut LP has the same rows
            return {**out, "outcome": "over_cap", "cut_kept_groups": 0, "seconds": time.perf_counter() - t0}
        kept = kept[fc["kept"]]
        out.update(cut_lower=fc["lower"], cut_margin=fc["margin"])
        if fc["lower"] > W_c + mu * cap + fc["margin"] or not _reach(mem[kept], table["n"]):
            return {**out, "outcome": "beaten", "cut_kept_groups": 0, "seconds": time.perf_counter() - t0}
    g = {keys[j] for j in kept}
    return {**out, "outcome": "open", "groups": g, "kept_groups": len(g), "cut_kept_groups": len(g),
            "seconds": time.perf_counter() - t0}


def screen(table, cap, cons, groups=None):
    """The node screen: the sales-only LP over the columns the node's constraints allow (and, with ``groups``, only
    those groups), with reduced-cost fixing on the sales row as in ``budget_columns``. Raises ``Infeasible`` when
    no fractional cover of the allowed columns exists, and ``covariate_paths.OverCap`` when the LP is over the cap
    or the columns fixing keeps no longer reach every market; both mean the node holds no cover under the cap.
    Otherwise returns ``groups`` (the groups fixing keeps, as sorted tuples), ``lp``, ``margin`` and
    ``columns`` (the allowed columns)."""
    out = _screen(table, cap, cons, groups)
    if out["outcome"] == "infeasible":
        raise Infeasible("no fractional cover obeys the node's constraints")
    if out["outcome"] == "over_cap":
        raise cp.OverCap(f"the node's sales LP is over the cap {cap}")
    return out


def screened_node(S, W, table, cap, cons, groups=None, max_steps=200, trace=None, kept=None):
    """``rows_node`` behind the node screen: a node the screen closes raises without a library solve, and an open
    one blocks the groups the screen's fixing drops. ``trace`` receives a "screen" event first, with the number
    of groups the screen was given (``given_groups``, None for every group). With ``kept`` (a dict), an open
    node's groups are stored under its constraints as a tuple."""
    out = _screen(table, cap, cons, groups)
    if trace is not None:
        trace({"event": "screen", "given_groups": None if groups is None else len(groups),
               **{k: v for k, v in out.items() if k != "groups"}})
    if out["outcome"] == "infeasible":
        raise Infeasible("no fractional cover obeys the node's constraints")
    if out["outcome"] == "over_cap":
        raise cp.OverCap(f"the node's sales LP is over the cap {cap}")
    if kept is not None:
        kept[tuple(tuple(c) for c in cons)] = out["groups"]
    return rows_node(S, W, cap, cons, max_steps=max_steps, trace=trace, groups=out["groups"])


def nested_node(S, W, table, cap, groups=None, max_steps=200):
    """A ``branch_and_bound`` node whose screen starts from its parent's groups (the root's from ``groups``). A
    child's constraints are its parent's plus one, so its covers are among the parent's, and every one of them
    under the cap uses only groups the parent's fixing kept: the child's fixing runs inside that set, at its own
    duals, and the sets are nested down the tree."""
    kept = {}

    def node(cons, trace=None):
        key = tuple(tuple(c) for c in cons)
        return screened_node(S, W, table, cap, cons, groups=kept.get(key[:-1], groups), max_steps=max_steps,
                             trace=trace, kept=kept)
    return node


def budget_groups(table, cap):
    """The groups (sorted member tuples) with at least one split ``budget_columns`` keeps. A group outside the set
    is in no exact cover under the cap, whatever its split."""
    return {tuple(sorted(table["members"][j])) for j in budget_columns(table, cap)["kept"]}



#: An integer key stays below this, inside an int64.
_KEY_LIMIT = 2 ** 62


def _key_base(ids, width):
    """The base of the integer keys of rows of at most ``width`` of the unit ids ``ids`` (a digit is an id plus
    one, zero the padding), or None when the ids do not key: one is negative, or a key would pass an int64."""
    ids = np.asarray(ids)
    if ids.size and int(ids.min()) < 0:
        return None
    base = int(ids.max(initial=-1)) + 2
    return base if base ** width < _KEY_LIMIT else None


def _row_keys(units, base):
    """One integer a row of ``units`` (ids plus one, zero the padding): the row's digits in ascending order read
    in ``base``. The padding sorts first and adds nothing, so two rows share a key exactly when they hold the
    same ids."""
    u = np.sort(units, axis=1)
    key = np.zeros(u.shape[0], np.int64)
    for i in range(u.shape[1]):
        key = key * base + u[:, i]
    return key


def _group_keys(groups, base, width):
    """The keys of the tuples in ``groups`` a row can be: at most ``width`` ids, each one of the pool's
    (0 to ``base - 2``). A tuple is read in its own order, so one that is not sorted has no row's key."""
    out = []
    for g in groups:
        if len(g) <= width and all(0 <= u <= base - 2 for u in g):
            key = 0
            for u in g:
                key = key * base + int(u) + 1
            out.append(key)
    return np.array(out, np.int64)


def outside(members, ids, groups, known=None):
    """The rows of ``members`` (positions into the unit ids ``ids``, -1 the padding) whose ids, sorted, are not a
    tuple of ``groups``: a boolean mask. Rows and tuples are compared as integer keys (``_row_keys``), the
    tuples' keys kept in ``known`` (a dict the caller holds across calls with one ``groups``) so they are built
    once; ids that do not key (``_key_base``) are compared as tuples, a row at a time. At 60 markets the
    tuple comparison took 9 s of a 70 s root over seven scorings of 523,625 groups."""
    members, ids = np.asarray(members), np.asarray(ids)
    width = members.shape[1]
    base = _key_base(ids, width)
    if base is None:
        return np.array([tuple(sorted(int(ids[p]) for p in m if p >= 0)) not in groups for m in members], bool)
    known = {} if known is None else known
    if (base, width) not in known:
        known[base, width] = _group_keys(groups, base, width)
    units = np.where(members >= 0, ids[np.maximum(members, 0)] + 1, 0)
    return ~np.isin(_row_keys(units, base), known[base, width])


@contextlib.contextmanager
def blocking(cons, groups=None):
    """Inside the block, the library scorer gives every group that breaks a constraint on whole groups
    (together, apart, and the one-without-the-other part of same) the blocked cost of ``columns.blocked_cost``
    (its bounds equal to it), as ``borders`` does a group with no admissible split, so the exact search keeps
    one only when no cover avoids it. A group holding both markets of a same or notsame constraint is rescored
    at its best split that obeys them (``covariate_paths.gap_cost`` on the scored rows, which the library's
    cost equals to rounding), and blocked when no split does; its bounds are that cost widened by four times
    the widest bound in the pool, a margin for a study, not the library's rigorous one. The scorer is restored
    on exit. With ``groups`` (sorted tuples of unit ids), every group outside it is blocked too (``outside``, the
    filter keyed once a block)."""
    from mlsynth.utils.pangeo_helpers import columns
    original = columns.score_columns
    known = {}

    def scored(unit_indices, Ypre, max_size, *args, **kwargs):
        pool = original(unit_indices, Ypre, max_size, *args, **kwargs)
        if not cons and groups is None:
            return pool
        where = {int(u): p for p, u in enumerate(pool.unit_indices)}

        def has(u):
            p = where.get(int(u))
            return np.zeros(len(pool), bool) if p is None else (pool.members == p).any(axis=1)
        blocked = np.zeros(len(pool), bool)
        if groups is not None:
            blocked |= outside(pool.members, pool.unit_indices, groups, known)
        split = [c for c in cons if c[0] in ("same", "notsame")]
        touched = np.zeros(len(pool), bool)
        for kind, u, v in cons:
            hu, hv = has(u), has(v)
            if kind in ("together", "same"):
                blocked |= hu != hv
            elif kind == "apart":
                blocked |= hu & hv
            if kind in ("same", "notsame"):
                touched |= hu & hv
        cost, lo, up, side = pool.cost.copy(), pool.cost_lo.copy(), pool.cost_up.copy(), pool.side_a.copy()
        widest = 4.0 * float((pool.cost_up - pool.cost_lo).max()) + 1e-15
        Y = np.asarray(Ypre, float)[pool.unit_indices]
        for j in np.flatnonzero(touched & ~blocked):
            pos = [int(p) for p in pool.members[j] if p >= 0]
            best = None
            for A, B in _splits(pos, int(max_size)):
                units_a = [int(pool.unit_indices[p]) for p in A]
                units_b = [int(pool.unit_indices[p]) for p in B]
                g = {"members": units_a + units_b, "side_a": units_a, "side_b": units_b}
                if allowed(g, split):
                    c = cp.gap_cost(Y, A, B)
                    if best is None or c < best[0]:
                        best = (c, A)
            if best is None:
                blocked[j] = True
                continue
            cost[j], lo[j], up[j] = best[0], max(0.0, best[0] - widest), best[0] + widest
            side[j] = sum(1 << i for i, p in enumerate(pos) if p in best[1])
        open_ = ~blocked
        M = columns.blocked_cost(pool.unit_indices.size, float(up[open_].max()) if open_.any() else 0.0)
        cost[blocked] = lo[blocked] = up[blocked] = M
        return dataclasses.replace(pool, cost=cost, cost_lo=lo, cost_up=up, side_a=side)
    columns.score_columns = scored
    try:
        yield
    finally:
        columns.score_columns = original


def rows_sub(S, W, cons, trace=None, groups=None):
    """``covariate_paths.rows_sub`` for one node, to be called inside ``blocking(cons, groups)``: a cover that
    keeps a blocked group, or one outside ``groups``, raises ``Infeasible``. ``sub(mu, start)`` passes the start
    design on to the library (``covariate_paths.rows_sub``)."""
    base = cp.rows_sub(S, W, {}, [0], trace=trace)

    def sub(mu, start=None):
        out = base(mu, start)
        if not all(allowed(g, cons) and (groups is None or tuple(sorted(g["members"])) in groups)
                   for g in out[0]):
            if trace is not None:
                trace({"event": "blocked", "mu": mu})
            raise Infeasible("the least cover keeps a blocked group")
        return out
    return sub


def table_node(table, cap, cons, max_steps=200, trace=None):
    """The Lagrangian envelope of one node over the column table."""
    return cp._lagrangian(table_sub(table, cons, trace), cap, max_steps, trace)


def rows_node(S, W, cap, cons, max_steps=200, trace=None, groups=None):
    """The Lagrangian envelope of one node with each subproblem on the library's exact search, whose own
    progress goes to its logger when ``trace`` is given. With ``groups``, every solve keeps to them, the
    weather-only one included: the envelope's lines must come from covers the node holds, and a line from a
    cover outside them lies below the node's dual function and stops the search at a weaker crossing."""
    with blocking(cons, groups):
        return cp._lagrangian(rows_sub(S, W, cons, trace, groups), cap, max_steps, trace)


def _model_max(over, under, cap):
    """The maximum over mu >= 0 of the least of the lines W + mu (K - cap) of the covers ``over`` (K above the
    cap) and ``under``, its mu, and the over and under covers whose lines are least there. The least over line
    rises and the least under line falls, so the maximum is at mu = 0 or where two of them cross."""
    Wo, Ko = np.array([c[1] for c in over]), np.array([c[2] for c in over])
    Wu, Ku = np.array([c[1] for c in under]), np.array([c[2] for c in under])
    cross = ((Wu[None, :] - Wo[:, None]) / (Ko[:, None] - Ku[None, :])).ravel()
    mus = np.concatenate([[0.0], cross[cross >= 0]])
    vo = (Wo[None, :] + mus[:, None] * (Ko - cap)[None, :]).min(axis=1)
    vu = (Wu[None, :] + mus[:, None] * (Ku - cap)[None, :]).min(axis=1)
    k = int(np.argmax(np.minimum(vo, vu)))
    mu = float(mus[k])
    io = int(np.argmin(Wo + mu * (Ko - cap)))
    iu = int(np.argmin(Wu + mu * (Ku - cap)))
    return mu, float(min(vo[k], vu[k])), over[io], under[iu]


def kelley(sub, cap, lines=(), max_steps=200, trace=None, starts=False):
    """The Lagrangian envelope search of ``covariate_paths._lagrangian`` started from known covers: Kelley's
    cutting-plane method on the one multiplier (Kelley, "The cutting-plane method for solving convex programs",
    1960), each cover a line W + mu (sales - cap) at or above the node's dual function g(mu) = min over its covers.
    ``lines`` are (design, weather, sales) of covers the node holds. Each step solves ``sub`` at the maximum of
    the least of the lines known and adds the line of the cover found; g at that mu is taken from the solve's
    certified lower bound, so the bound holds when a solve stops short of its proof, and the search ends when the
    cover found lies on the model there. With no cover over the cap known, the model's maximum is at mu = 0 and
    the weather-only solve runs; with none under it, the sales-only one does (``covariate_paths.OverCap`` when
    its cover is over the cap). Without ``lines`` this is the cold search: weather only, then sales only, then
    the crossings. Returns ``_lagrangian``'s dict plus ``covers``: every cover given or found, as
    (design, weather, sales). ``trace`` receives a "warm" event with the lines given (``over`` and ``under`` the
    cap, ``least_over``: the least weather among them is over it) and one "step" event per crossing solve.

    With ``starts``, each solve is called as ``sub(mu, start)``, ``start`` the known cover least at mu (weather at
    0, sales for the sales-only solve, weather + mu sales otherwise), None when none is known. Every cover known
    is one the node holds, so it is a design the library's search may start from: without one, its first
    design comes from a capped search over the groups of least reduced cost, which in a node whose screen
    blocked most groups can hold a blocked group, cost ``columns.blocked_cost``, and leave the search to repair
    it."""
    covers = [(list(d), float(Wd), float(Kd)) for d, Wd, Kd in lines]

    def solve(mu):
        if not starts:
            return sub(mu)
        if not covers:
            return sub(mu, start=None)
        at = (lambda c: c[1]) if mu == 0.0 else (lambda c: c[2]) if mu is None else (lambda c: c[1] + mu * c[2])
        return sub(mu, start=min(covers, key=at)[0])
    if trace is not None:
        trace({"event": "warm", "lines": len(covers), "over": sum(c[2] > cap for c in covers),
               "under": sum(c[2] <= cap for c in covers),
               "least_over": bool(covers) and min(covers, key=lambda c: c[1])[2] > cap})
    best, W_best = None, math.inf
    for d, Wd, Kd in covers:
        if Kd <= cap and Wd < W_best:
            best, W_best = d, Wd
    bound, mu_best, n, certified = -math.inf, 0.0, 0, True

    def result(lo, hi):
        return {"bound": bound, "mu": mu_best, "incumbent": best, "incumbent_weather": W_best, "subproblems": n,
                "certified": certified, "lo": lo, "hi": hi, "covers": covers}
    for _ in range(max_steps + 2):
        over = [c for c in covers if c[2] > cap]
        under = [c for c in covers if c[2] <= cap]
        if not over:
            x, W_x, K_x, lower = solve(0.0)
            n += 1
            covers.append((x, W_x, K_x))
            certified = certified and lower >= W_x
            if lower > bound:
                bound, mu_best = lower, 0.0
            if K_x <= cap:
                if W_x < W_best:
                    best, W_best = x, W_x
                return result(x, None)
            continue
        if not under:
            x, W_x, K_x, _ = solve(None)
            n += 1
            if K_x > cap:
                raise cp.OverCap(f"no cover keeps its sales cost within the cap {cap} (the least is {K_x})")
            covers.append((x, W_x, K_x))
            if W_x < W_best:
                best, W_best = x, W_x
            continue
        mu, model, c_over, c_under = _model_max(over, under, cap)
        x, W_x, K_x, lower = solve(mu)
        n += 1
        covers.append((x, W_x, K_x))
        certified = certified and lower >= W_x + mu * K_x
        g = lower - mu * cap
        if g > bound:
            bound, mu_best = g, mu
        if trace is not None:
            trace({"event": "step", "step": n, "mu": mu, "line": model, "weather": W_x, "sales": K_x,
                   "lower": lower, "g": g, "bound": bound, "cap": cap, "lines": len(covers) - 1})
        if K_x <= cap and W_x < W_best:
            best, W_best = x, W_x
        if W_x + mu * (K_x - cap) >= model - 1e-12 * max(1.0, abs(model), mu * abs(cap)):
            return result(c_over[0], c_under[0])
    raise RuntimeError(f"the envelope did not close in {max_steps} subproblems")  # pragma: no cover - each step adds a line below the model, and the covers are finite


def inherit(covers, cons, groups=None):
    """The covers, as (design, weather, sales), that a node under ``cons`` holds: each group obeys the
    constraints and, with ``groups``, is one of them."""
    return [c for c in covers if all(allowed(g, cons) for g in c[0])
            and (groups is None or all(tuple(sorted(g["members"])) in groups for g in c[0]))]


def warm_node(S, W, table, cap, groups=None, max_steps=200, lines=True, cut=True, start=True):
    """A ``branch_and_bound`` node (called with ``with_incumbent``) that starts from what its parent found. Its
    screen is given the parent's groups (the root's from ``groups``), as in ``nested_node``, and cuts them
    against the incumbent at the parent's multiplier (``_screen``'s ``cut``; ``Beaten`` when no cover is left
    that beats it). Its envelope (``kelley``) starts from every cover its parent held that it holds too
    (``inherit``): a child's covers are among its parent's, so each such cover's line is at or above the child's
    dual function. An incumbent only falls down the tree, so a child's cut groups lie inside its parent's cut.
    ``lines`` and ``cut`` switch the two apart for the ablation: without ``lines`` every envelope starts from no
    cover, and without ``cut`` the screen is ``nested_node``'s. With ``start``, every solve starts the library's
    search from the cover the node knows that is least at its multiplier (``kelley``'s ``starts``)."""
    store = {}

    def node(cons, trace=None, incumbent=math.inf):
        key = tuple(tuple(c) for c in cons)
        parent = store.get(key[:-1]) if key else None
        given = groups if parent is None else parent[0]
        against = None if parent is None or not cut else (incumbent, parent[2])
        out = _screen(table, cap, cons, given, against)
        if trace is not None:
            trace({"event": "screen", "given_groups": None if given is None else len(given),
                   **{k: v for k, v in out.items() if k != "groups"}})
        if out["outcome"] == "infeasible":
            raise Infeasible("no fractional cover obeys the node's constraints")
        if out["outcome"] == "over_cap":
            raise cp.OverCap(f"the node's sales LP is over the cap {cap}")
        if out["outcome"] == "beaten":
            raise Beaten("no cover under the cap at the node beats the incumbent")
        held = [] if parent is None or not lines else inherit(parent[1], cons, out["groups"])
        with blocking(cons, out["groups"]):
            res = kelley(rows_sub(S, W, cons, trace, out["groups"]), cap, held, max_steps, trace, starts=start)
        store[key] = (out["groups"], res["covers"], res["mu"])
        return res
    return node


def branch_and_bound(node, cap, node_limit=10_000, rel_gap=1e-9, log=None, trace=None,
                     with_incumbent=False, time_limit=None, clock=None):
    """Best-first branch and bound over the Lagrangian envelope. ``node(cons, trace)`` returns the envelope of one node
    under the constraints ``cons`` (``covariate_paths._lagrangian``'s dict, with its crossing covers ``lo`` and
    ``hi``) or raises ``Infeasible`` / ``covariate_paths.OverCap`` when the node holds no cover within the cap.
    A node closes when its bound reaches the incumbent less ``rel_gap`` of it; one whose envelope is a single
    cover that does not reach its bound stays open at it without branching, and that bound stays in the final
    one. A node whose solves stopped short of a proof branches like any other: its bound is the solves' own
    lower bounds, and its two children hold every cover it held. Returns the best design, its weather cost, the bound proved (the least over
    the open nodes and the incumbent), the nodes solved, the nodes left open, ``proved``: the bound reaches
    the incumbent, and ``stopped``: "node_limit" or "time_limit" when a limit ended the search with nodes still
    open, else None.

    ``time_limit``, in seconds of ``clock`` (``time.perf_counter`` by default), is checked between nodes: the
    root always runs, and a node under way finishes, so the search can run past the limit by one node's time.
    The bound it returns is still valid, the least over the nodes left open. Raises ``covariate_paths.OverCap`` when no cover keeps within the cap at all. With
    ``with_incumbent``, ``node`` is called as ``node(cons, trace, incumbent)``, the incumbent's weather (infinite
    before one is found), and may raise ``Beaten`` for a node that holds no cover better than it, which closes.

    ``trace``, when given, receives every event of the search, each tagged with its node: the node's own solves
    and envelope steps (passed to ``node``), then one "node" event with its constraints, depth, parent bound,
    bound, incumbent, outcome ("branched", "closed", "infeasible", "over_cap", "beaten", "unbranched"), the branch taken,
    the crossing covers' groups and the seconds. Without it nothing is emitted."""
    import time
    if node_limit < 1:
        raise ValueError("node_limit must be at least 1")
    if time_limit is not None and not time_limit > 0:
        raise ValueError("time_limit must be positive")
    clock = time.perf_counter if clock is None else clock
    start = clock() if time_limit is not None else None
    stopped = None
    best, W_best = None, math.inf
    heap = [(-math.inf, 0, ())]
    stuck = math.inf
    nodes, order = 0, 1

    def closes(b):
        return b >= W_best - rel_gap * max(1.0, abs(W_best))
    while heap:
        b, _, cons = heap[0]
        if closes(b):
            heapq.heappop(heap)
            continue
        if nodes >= node_limit:
            stopped = "node_limit"
            break
        if nodes and time_limit is not None and clock() - start >= time_limit:
            stopped = "time_limit"
            break
        heapq.heappop(heap)
        nodes += 1
        t0 = time.perf_counter()
        tag = None if trace is None else (lambda e, k=nodes: trace({**e, "node": k}))

        def done(outcome, **extra):
            if trace is not None:
                trace({"event": "node", "node": nodes, "depth": len(cons), "cons": [list(c) for c in cons],
                       "parent_bound": b, "incumbent": W_best, "open": len(heap), "outcome": outcome,
                       "seconds": time.perf_counter() - t0, **extra})
        try:
            out = node(list(cons), tag, W_best) if with_incumbent else node(list(cons), tag)
        except Beaten:
            done("beaten")
            continue
        except Infeasible:
            done("infeasible")
            continue
        except cp.OverCap:
            if nodes == 1:
                raise
            done("over_cap")
            continue
        if out["incumbent_weather"] < W_best:
            best, W_best = out["incumbent"], out["incumbent_weather"]
        bound = max(b, out["bound"])
        if log is not None:
            log(nodes, len(heap), bound, W_best, len(cons))
        covers = {"bound": bound, "node_bound": out["bound"], "mu": out.get("mu"), "certified": out["certified"],
                  "subproblems": out.get("subproblems"), "covers_held": len(out.get("covers", ())),
                  "lo": [members(g) for g in out["lo"]] if out["lo"] is not None else None,
                  "hi": [members(g) for g in out["hi"]] if out["hi"] is not None else None}
        if closes(bound):
            done("closed", **covers)
            continue
        if out["hi"] is None:
            stuck = min(stuck, bound)
            done("unbranched", **covers)
            continue
        kids = branch(out["lo"], out["hi"])
        done("branched", branch="pair" if kids[0][0] == "together" else "half", pair=list(kids[0][1:]),
             children=[[list(c) for c in cons + (child,)] for child in kids], **covers)
        for child in kids:
            heapq.heappush(heap, (bound, order, cons + (child,)))
            order += 1
    open_bound = min([h[0] for h in heap if not closes(h[0])], default=math.inf)
    bound = min(W_best, open_bound, stuck)
    return {"design": best, "weather": W_best, "bound": bound, "nodes": nodes, "open": len(heap),
            "proved": closes(bound), "stopped": stopped}


def trace_to_parquet(path):
    """Copy a jsonl trace to ``<path minus .jsonl>.parquet`` and return the parquet path.

    One key can hold a count in one event and a list in another (``groups`` is the number kept at the
    filter and the solve's group list at a solve), which parquet cannot store in one column. A column
    holding any list or dict is therefore written as JSON text, one value per row, with nulls kept as
    nulls; every other column keeps its type.
    """
    import json
    import pandas as pd
    rows = [json.loads(line) for line in open(path)]
    frame = pd.DataFrame(rows)
    for col in frame.columns:
        if any(isinstance(v, (list, dict)) for v in frame[col]):
            frame[col] = [None if v is None or (isinstance(v, float) and v != v) else json.dumps(v)
                          for v in frame[col]]
    out = path[:-len(".jsonl")] + ".parquet"
    frame.to_parquet(out)
    return out


def run(seed, log, progress, n=cp.N_FRONTIER, k=cp.K_FRONTIER, node_limit=200, trace_dir=None,  # pragma: no cover - the study run itself, measured by its log
        filtered=False, screened=False, nested=False, warm=False, warm_lines=True, warm_cut=True,
        warm_start=True, done=frozenset()):
    """The budget arm by branch and bound on the library search, on ``covariate_paths``' panels (14 markets in 2
    communities, compared with the MIP optimum in ``l*.jsonl``; or 28 in 4, with n = N, k = K), one record per
    cap in ``log`` and one line per node in the open file ``progress``. With ``trace_dir`` (gitignored
    ``traces/``), every solve, envelope step and node goes to ``trace_<n>_<seed>.jsonl`` as it happens, copied
    to parquet after each cap, and the library search's own log to ``library_<n>_<seed>.log``. With
    ``filtered``, every node blocks the groups ``budget_groups`` rules out at the cap (arm ``filtered``); with
    ``screened``, every node goes through ``screened_node`` first (arm ``screened``, given the filter's groups
    when both are on); with ``nested``, through ``nested_node``, each screen given its parent's groups (arm
    ``nested``); with ``warm``, through ``warm_node``, each child starting from its parent's groups and covers
    and cut against the incumbent (arm ``warm``; ``warm_lines`` / ``warm_cut`` off give the ablation arms
    ``warm-cut``, ``warm-lines`` and ``warm-none``, named for what is left on, and ``-nostart`` appended when
    ``warm_start`` is off). Caps whose eps is in ``done`` are skipped, so a run cut short
    resumes where it stopped."""
    import json
    import logging
    import os
    import time
    from mlsynth.utils.pangeo_helpers import columns
    tfile, handler = None, None
    if trace_dir is not None:
        os.makedirs(trace_dir, exist_ok=True)
        tpath = os.path.join(trace_dir, f"trace_{n}_{seed}.jsonl")
        tfile = open(tpath, "a", buffering=1)
        handler = logging.FileHandler(os.path.join(trace_dir, f"library_{n}_{seed}.log"))
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
        lib = logging.getLogger("mlsynth.utils.pangeo_helpers")
        lib.addHandler(handler)
        lib.setLevel(logging.DEBUG)
    XD, XH, z = cp.panel(seed, n=n, k=k)
    CD, CH = cp.prepare(XD, XH, 1.0)
    S, Wr = CD[:, :, 0], cp.stack(CD[:, :, 1:])
    columns.solve_exact(np.arange(n), np.ascontiguousarray(S), cp.Q)
    zK = cp.design_cost(S, columns.solve_exact(np.arange(n), np.ascontiguousarray(S), cp.Q)[0])
    table = cp.column_table(S, Wr) if filtered or screened or nested or warm else None
    left = "" if warm_lines and warm_cut else "-lines" if warm_lines else "-cut" if warm_cut else "-none"
    left += "" if warm_start else "-nostart"
    name = ("warm" + left if warm else "nested" if nested else "screened" if screened else "filtered" if filtered
            else "branch")
    try:
        for eps in cp.EPS[1:]:
            if round(eps, 6) in done:
                continue
            cap = (1 + eps) * zK * (1 + 1e-12) + 1e-12
            t = time.perf_counter()
            trace = None
            if tfile is not None:
                def trace(e, eps=eps, t=t):
                    tfile.write(json.dumps({"seed": seed, "n": n, "eps": eps, "t": time.perf_counter() - t, **e},
                                           default=float) + "\n")
                if handler is not None:
                    handler.stream.write(f"==== seed {seed} eps {eps:g}\n")
                    handler.flush()

            def line(node, open_, bound, W, depth):
                progress.write(f"seed {seed} eps {eps:g} node {node} open {open_} depth {depth} "
                               f"bound {bound:.10g} incumbent {W:.10g} {time.perf_counter() - t:.1f}s\n")
                progress.flush()
            root = {}
            groups, kept, t_filter = None, None, 0.0
            if filtered:
                groups = budget_groups(table, cap)
                kept = len(groups)
                t_filter = time.perf_counter() - t
                if trace is not None:
                    trace({"event": "filter", "kept_groups": kept, "groups": len(table["members"]),
                           "seconds": t_filter})

            nest = nested_node(S, Wr, table, cap, groups=groups) if nested else None
            hot = (warm_node(S, Wr, table, cap, groups=groups, lines=warm_lines, cut=warm_cut, start=warm_start)
                   if warm else None)

            def node(cons, tr, incumbent=math.inf):
                if warm:
                    out = hot(cons, tr, incumbent)
                elif nested:
                    out = nest(cons, tr)
                elif screened:
                    out = screened_node(S, Wr, table, cap, cons, groups=groups, trace=tr)
                else:
                    out = rows_node(S, Wr, cap, cons, trace=tr, groups=groups)
                if not root:
                    root.update(bound=out["bound"], weather=out["incumbent_weather"])
                return out
            out = branch_and_bound(node, cap, node_limit=node_limit, log=line, trace=trace, with_incumbent=warm)
            log(seed=seed, arm=f"{name} {eps:g}", n=n, kept_groups=kept,
                filter_seconds=t_filter, seconds=time.perf_counter() - t, z_kpi=zK,
                nodes=out["nodes"], open=out["open"], proved=out["proved"], bound=out["bound"],
                weather=out["weather"], root_bound=root["bound"], root_weather=root["weather"],
                gap=(out["weather"] - out["bound"]) / out["weather"],
                root_gap=(root["weather"] - root["bound"]) / root["weather"],
                in_sales_ratio=cp.design_cost(S, out["design"]) / zK)
            if tfile is not None:
                tfile.flush()
                try:
                    trace_to_parquet(tpath)
                except Exception as exc:  # the jsonl is the record; the parquet copy is a convenience
                    progress.write(f"parquet copy failed: {exc!r}\n")
    finally:
        if tfile is not None:
            tfile.close()
            logging.getLogger("mlsynth.utils.pangeo_helpers").removeHandler(handler)
            handler.close()


if __name__ == "__main__":  # pragma: no cover - entry point
    import json
    import os
    import sys
    out_path, prog_path, n, k, limit = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    trace_dir = sys.argv[6] if sys.argv[6] != "-" else None
    seeds = [int(s) for s in sys.argv[7:]]
    finished = set()
    if os.path.exists(out_path):
        with open(out_path) as fh:
            finished = {(r["seed"], round(float(r["arm"].split()[1]), 6)) for r in map(json.loads, fh) if r.get("n") == n}
    with open(out_path, "a") as fh, open(prog_path, "a", buffering=1) as prog:
        def log(**row):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        for s in seeds:
            run(s, log, prog, n=n, k=k, node_limit=limit, trace_dir=trace_dir,
                filtered=os.environ.get("CB_FILTERED") == "1", screened=os.environ.get("CB_SCREEN") == "1",
                nested=os.environ.get("CB_NESTED") == "1", warm=os.environ.get("CB_WARM") == "1",
                warm_lines=os.environ.get("CB_WARM_LINES", "1") == "1", warm_cut=os.environ.get("CB_WARM_CUT", "1") == "1",
                warm_start=os.environ.get("CB_WARM_START", "1") == "1",
                done=frozenset(e for t, e in finished if t == s))
