"""The budget arm solved by one tree that carries the cap: least weather cost over the exact covers whose sales
cost is within a cap.

``cover_branch`` bounds each node of a Ryan-Foster tree by the Lagrangian envelope, every point of it an exact
search of the whole panel, about 1.5 s a node at 40 markets. Its bound is the best over mixes of covers whose
average sales meet the cap, which sits below every single cover, so the tree's nodes are spent closing that gap.
Here the columns are every split of every group the cap's filter keeps (``cover_branch.budget_groups``), and one
depth-first tree enumerates the covers that could beat the incumbent, at microseconds a node:

Tree (``search``). The library's volume tree (``mlsynth.utils.pangeo_helpers.vtree``: Algorithm X branching, a
volume-algorithm bound and reduced-cost fixing at every node, children in order of reduced cost) on the cost
W + mu K for a fixed multiplier mu >= 0, with three changes. (1) The target: a cover within the cap with weather
below U has W + mu K < U + mu cap, so a node is cut when its bound on W + mu K reaches U + mu cap; this is the
Lagrangian bound at mu (Conforti, Cornuejols and Zambelli, "Integer Programming", Springer GTM 271, 2014,
Proposition 8.1, p. 322), valid for any mu >= 0 and any cover multipliers. (2) The sales cut: for multipliers y
on the markets with K_G - sum_{i in G} y_i >= -s for every column G, the sales of any completion of a node are at
least the sum of y over the markets left less s for each group still to place, so a child whose sales so far plus
that reach past the cap has no cover within it. (3) A design is kept only when its sales are within the cap and its
weather is below U, and then U falls to its weather; a cover of lower W + mu K over the cap is passed over. The
covered-set table of the library's tree is not used: two paths to the same markets differ in sales left.

Finder (``popmusic``). The tree proves in seconds from the optimum and can take minutes to reach it from the
root's design, so the design is lowered first by the library's POPMUSIC schedule (``.popmusic``: every group seeds
a cluster of the groups nearest it by centroid, clusters grow by market count, a cluster searched once is not
searched again) with the same tree on each cluster's markets, under the sales the rest of the design leaves.

Tries. The tree takes a node's children in order of reduced cost, so cover multipliers that differ in the
thirteenth digit can order two near-tied children either way, and on some clusters one order reaches a better
cover within 10,000 nodes while the other places 2,000,000 and finds none. A cluster's search is therefore run as
up to ``TRIES`` tries of ``SUB_LIMIT`` nodes each: the first on the multipliers given, each later one on the
multipliers moved by a seeded draw of relative size ``JITTER`` (``_jitter``), stopping at the first try that
proves the cluster or returns a cover. Every try is the exact tree, so a cover taken is within the cap and below
the cluster's weather whatever the draw. Measured in scratch (one seed of the Recast panels, single-threaded),
against one try of 2,000,000 nodes: the twelve 40-market cases 166 s for 384 s, with the finder's design at most
0.6% above the optimum for 2.6%; A1 at 60 markets, caps 1% and 5%, 182 s for 267 s; A1 at 75 markets and the 1%
cap 565 s for 1,063 s. One try of 50,000 nodes, the same limit with no second order, left A1 at 60 markets and
the 5% cap 0.3% above its optimum and unproved at 900 s, where four tries proved it in 138 s.

Deep pass. Four tries of 50,000 nodes end some clusters short of a cover that one search of 2,000,000 nodes
reaches: on A2 at 60 markets and the 5% cap the tries end 0.24% above the optimum and the proof does not finish
in 900 s, where one deep search a cluster ended 0.10% above and the proof took 75 s. A deep pass over every
cluster costs minutes where the tries had reached the optimum (373 s on A1 at 75 markets and the 1% cap, whose
proof places 25 million nodes), so neither order of pass and proof serves both panels. ``solve`` starts the proof
from the tries' design on a thread of its own and runs the deep pass (``DEEP_LIMIT`` nodes, one try a cluster)
beside it: a proof that ends proved stops the pass, and a pass that lowers the design stops the proof, which runs
once more from the lower design. Both ends stop the other's search where it stands, as the time limit does: one
deep search took 160 s on A4 at 75 markets and the 2% cap, and a pass that read its flag between clusters ran
that cell to 1,008 s under a limit of 900 s.
Measured on the built code before that change (one seed of the Recast panels, 900 s limit, wall
time, two threads while the pass and the proof overlap), against the tries alone: A2 at 60 markets proves the 5%
cap in 412 s and the 10% cap in 377 s, both unproved at 900 s with the tries alone, and the pass's design is the
optimum in both; A4 at 60 markets and the 10% cap stays unproved (gap 3.1%, its design 0.41% lower); A1 at 75
markets and the 1% cap 618 s against 627 s; the other twenty-one cells at 40 and 60 markets prove the same
optima, the twelve at 40 markets in 199 s in all against 181 s and the nine at 60 markets in 762 s against 780 s.
In scratch, a pass run before the proof took 1,002 s on A1 at 75 markets and the 1% cap, and four tries of
500,000 nodes in place of the one deep search left A2 at 60 markets and the 5% cap unproved at 900 s.

Rigour. Costs are taken as the table gives them. Every sum a decision rests on is bounded outward as the
library's tree bounds its own (Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed., SIAM, 2002,
Lemma 3.1, through ``vtree._low`` and ``vtree._up``): a design is kept when the upper bound of its sales is
within the cap and the upper bound of its weather is below U; a node is cut on the lower bound of its cost; and
``lower``, the least of U and the weather lower bounds of the designs reached whose sales may be within the cap,
is at most the optimum when the tree ends under its limits.

Measured in scratch before this build (one seed of the Recast panels, single-threaded): the twelve 40-market
cases and six 60-market cases all proved, the 40-market ones at the optima HiGHS and ``cover_branch`` report; the
three 60-market cases ``cover_branch`` left unproved at 900 s proved in 97 to 390 s.
"""
import math
import threading
import time

import numpy as np

from benchmarks.studies.supergeo import cover_branch as cb
from benchmarks.studies.supergeo import covariate_paths as cp
from mlsynth.utils.pangeo_helpers import popmusic as pm
from mlsynth.utils.pangeo_helpers import vtree
from mlsynth.utils.pangeo_helpers.columns import _linprog
from mlsynth.utils.pangeo_helpers.vtree import (_bound_at, _ETA, _gam, _has, _low, _padded, _units_left, _up,
                                                _volume, njit)

ALPHA, DELTA = pm.ALPHA, pm.DELTA
SUB_LIMIT = 50_000              # nodes one try of a cluster's search may place
TRIES = 4                       # tries a cluster's search is given
JITTER = 1e-6                   # size of the draw that moves the multipliers of a later try, relative to their level
DEEP_LIMIT = 2_000_000          # nodes a cluster's one search may place in the pass beside the proof
NODE_LIMIT = 200_000_000        # nodes the proof tree may place
PROGRESS = 16                   # length of a progress array
(P_NODES, P_UPPER, P_DEPTH, P_DESIGNS, P_OVER, P_IMPROVED, P_SALES_CUTS, P_BOUND_CUTS, P_WORK, P_LOWEST,
 P_ROOT_DONE, P_ROOT_TOTAL) = range(12)
_STATUS = ("proved", "node_limit", "stopped")


def column_arrays(table, groups=None):
    """The table's columns as arrays: ``mem`` (one row a column, its markets in ascending order, -1 past the
    last), ``weather``, ``kpi`` and ``index`` (each row's column of the table). With ``groups`` (sorted member
    tuples), only the columns of those groups, in table order."""
    members = [tuple(sorted(int(u) for u in m)) for m in table["members"]]
    index = np.array([j for j, m in enumerate(members) if groups is None or m in groups], dtype=np.int64)
    mem = -np.ones((index.size, 4), dtype=np.int64)
    for i, j in enumerate(index):
        mem[i, :len(members[j])] = members[j]
    return {"mem": mem, "weather": np.asarray(table["weather"], float)[index],
            "kpi": np.asarray(table["kpi"], float)[index], "index": index}


def slack_of(cost, mem, pi):
    """The least s >= 0 with cost_G - sum_{i in G} pi_i >= -s for every column G, the reduced costs rounded
    down by their own rounding (at most five terms a column)."""
    cost, pi = np.asarray(cost, float), np.asarray(pi, float)
    if cost.size == 0:
        return 0.0
    held = np.where(mem >= 0, pi[mem], 0.0)
    low = cost - held.sum(1) - (_gam(6) * (np.abs(cost) + np.abs(held).sum(1)) + _ETA)
    return float(max(0.0, -low.min()))


def cover_duals(cost, mem, n):
    """The cover rows' duals of the LP min cost'x over the fractional covers of the ``n`` markets by the columns
    ``mem``, and their slack (``slack_of``): for any cover, its cost is at least the duals' sum less the slack
    for each of its groups."""
    cost = np.asarray(cost, float)
    r, c = np.nonzero(mem >= 0)
    from scipy.sparse import csr_matrix
    A = csr_matrix((np.ones(r.size), (mem[r, c], r)), shape=(n, mem.shape[0]))
    res = _linprog(cost, A_eq=A, b_eq=np.ones(n), bounds=(0, None), method="highs")
    if res.status != 0:
        raise ValueError(f"the columns hold no fractional cover of the {n} markets: {res.message}")
    pi = np.asarray(res.eqlin.marginals, float)
    return pi, slack_of(cost, mem, pi)


@njit(cache=False, nogil=True)
def _tree(mem, gm, clo, kc, wc, pik, slack, epi, capk, mu, upper, n, pi0, T, node_limit, prog, kappa,
          stop, lam0, green, red, nred):  # pragma: no cover - compiled; checked through search
    """The capped tree (module docstring). Returns (status, upper, design positions); the counts go to ``prog``."""
    C, Wm = mem.shape
    Wd = gm.shape[1]
    D = n // 2 + 2
    cap = max(4 * C, 1024)
    buf = np.empty(cap, dtype=np.int64)
    cbuf = np.empty(cap, dtype=np.int64)
    off = np.zeros(D + 1, dtype=np.int64)
    coff = np.zeros(D + 1, dtype=np.int64)
    nopen = np.zeros(D + 1, dtype=np.int64)
    ncand = np.zeros(D + 1, dtype=np.int64)
    cpos = np.zeros(D + 1, dtype=np.int64)
    pis = np.zeros((D + 1, n))
    sig = np.zeros(D + 1)
    unc = np.zeros((D + 1, Wd), dtype=np.uint64)
    left = np.zeros(D + 1, dtype=np.int64)    # markets not yet covered at each depth
    flo = np.zeros(D + 1)                     # the chosen groups' W + mu K (lower ends) and its magnitudes
    fab = np.zeros(D + 1)
    fk = np.zeros(D + 1)                      # their sales and weather, each with its magnitudes
    fka = np.zeros(D + 1)
    fw = np.zeros(D + 1)
    fwa = np.zeros(D + 1)
    sk = np.zeros(D + 1)                      # the sales multipliers summed over the markets left
    chosen = np.empty(D + 1, dtype=np.int64)
    design = np.empty(D + 1, dtype=np.int64)
    dsize = 0
    memp = _padded(mem, n)                    # the volume step's members and unit arrays (vtree._volume)
    xt = np.empty(C)
    xbar = np.empty(C)
    rcl = np.empty(C)
    keyb = np.empty(C)
    v = np.empty(n + 1)
    vn = np.empty(n + 1)
    r0 = np.empty(n + 1)
    r1 = np.empty(n + 1)
    pit = np.empty(n + 1)
    pib = np.empty(n + 1)
    pf = np.empty(n + 1)
    pin = np.empty(n)
    ul = np.empty(n, dtype=np.int64)
    cnt = np.zeros(n, dtype=np.int64)
    act = np.empty(C, dtype=np.int64)
    actj = np.empty(C, dtype=np.int64)
    sup = np.empty(C, dtype=np.int64)
    supj = np.empty(C, dtype=np.int64)
    ins = np.zeros(C, dtype=np.int8)
    newp = np.empty(C, dtype=np.int64)
    negp = np.empty(C, dtype=np.int64)
    negv = np.empty(C)
    cc = np.empty(0)                          # the packed layout's arrays, unused in the general layout
    cm = np.empty(0, dtype=np.uint64)
    cx = np.empty((0, 0), dtype=np.uint64)
    pic = np.empty(0)
    pos = np.empty(0, dtype=np.int64)
    U = upper
    tgt = U + mu * capk
    tgt = tgt + (_gam(3) * (abs(U) + abs(mu * capk)) + _ETA)
    lowest = np.inf
    nodes = 0
    status = 0
    for j in range(C):
        buf[j] = j
    nopen[0] = C
    left[0] = n
    for u in range(n):
        unc[0, u >> 6] |= np.uint64(1) << np.uint64(u & 63)
        sk[0] += pik[u]
    d = 0
    enter = True
    while True:
        if not enter:
            while d >= 0 and cpos[d] >= ncand[d]:
                d -= 1
            if d < 0:
                break
            if nodes >= node_limit:
                status = 1
                break
            if stop[0] != 0:
                status = 2
                break
            a = cbuf[coff[d] + cpos[d]]
            cpos[d] += 1
            nodes += 1
            if nodes % 1024 == 0:
                prog[P_NODES] = nodes
                prog[P_UPPER] = U
                prog[P_DEPTH] = d
                prog[P_ROOT_DONE] = cpos[0]
                prog[P_ROOT_TOTAL] = ncand[0]
            chosen[d] = a
            ka = fk[d] + kc[a]
            kaa = fka[d] + abs(kc[a])
            sa = sk[d]
            size = 0
            for w in range(Wm):
                uu = mem[a, w]
                if uu >= 0:
                    sa -= pik[uu]
                    size += 1
            k_low = _low(ka, kaa, d + 1)
            if left[d] == size:                # a design
                prog[P_DESIGNS] += 1
                if k_low > capk:
                    prog[P_OVER] += 1
                    continue
                wa = fw[d] + wc[a]
                waa = fwa[d] + abs(wc[a])
                w_low = _low(wa, waa, d + 1)
                if w_low < lowest:
                    lowest = w_low
                w_up = _up(wa, waa, d + 1)
                if _up(ka, kaa, d + 1) <= capk and w_up < U:
                    U = w_up
                    tgt = U + mu * capk
                    tgt = tgt + (_gam(3) * (abs(U) + abs(mu * capk)) + _ETA)
                    prog[P_IMPROVED] += 1
                    dsize = d + 1
                    for e in range(d + 1):
                        design[e] = chosen[e]
                continue
            rest = (left[d] - size) // 2       # the most groups a completion can hold
            least = k_low + sa - epi - rest * slack
            least = least - (_gam(5) * (abs(k_low) + abs(sa) + epi + rest * slack) + _ETA)
            if least > capk:                   # the sales cut
                prog[P_SALES_CUTS] += 1
                continue
            need = off[d] + nopen[d] + nopen[d]
            if need > buf.size:
                nb = np.empty(2 * need, dtype=np.int64)
                nb[:buf.size] = buf
                buf = nb
            o1 = off[d] + nopen[d]
            prog[P_WORK] += nopen[d]
            m = 0
            for i in range(nopen[d]):
                j = buf[off[d] + i]
                clash = False
                for w in range(Wd):
                    if gm[j, w] & gm[a, w] != np.uint64(0):
                        clash = True
                        break
                if not clash:
                    buf[o1 + m] = j
                    m += 1
            if m == 0:
                continue
            off[d + 1] = o1
            nopen[d + 1] = m
            for w in range(Wd):
                unc[d + 1, w] = unc[d, w] & ~gm[a, w]
            left[d + 1] = left[d] - size
            flo[d + 1] = flo[d] + clo[a]
            fab[d + 1] = fab[d] + abs(clo[a])
            fk[d + 1] = ka
            fka[d + 1] = kaa
            fw[d + 1] = fw[d] + wc[a]
            fwa[d + 1] = fwa[d] + abs(wc[a])
            sk[d + 1] = sa
            d += 1
        enter = False
        if d == 0:
            for u in range(n):
                pin[u] = pi0[u]
            s_in = 0.0
        else:
            for u in range(n):
                pin[u] = pis[d - 1, u]
            s_in = sig[d - 1]
        f_lo = _low(flo[d], fab[d], d)
        nl = _units_left(unc[d], n, ul)
        s_out, _, priced = _volume(memp, clo, buf, off[d], nopen[d], ul, nl, n, 0, pin, s_in, tgt - f_lo, T,
                                   pib, xt, xbar, v, vn, r0, r1, pit, act, actj, pf, kappa, sup, supj, ins, newp,
                                   negp, negv, cc, cm, cx, pic, pos, None, np.int64(1), lam0, green, red, nred)
        L = _bound_at(mem, clo, buf, off[d], nopen[d], pib, s_out, unc[d], n, 0, rcl)
        prog[P_WORK] += priced + nopen[d]
        tot = L + f_lo
        tot = tot - (_gam(2) * abs(tot) + _ETA)
        ncand[d] = 0
        cpos[d] = 0
        if tot >= tgt:
            prog[P_BOUND_CUTS] += 1
            if d == 0:
                break
            d -= 1
            continue
        for u in range(n):
            pis[d, u] = pib[u]
        sig[d] = s_out
        m = 0
        for i in range(nopen[d]):              # reduced-cost fixing at the node
            lo = rcl[i]
            if lo > 0.0:
                tj = L + lo + f_lo
                tj = tj - (_gam(3) * (abs(L) + lo + abs(f_lo)) + _ETA)
                if tj >= tgt:
                    continue
            buf[off[d] + m] = buf[off[d] + i]
            m += 1
        nopen[d] = m
        for u in range(n):
            cnt[u] = 0
        for i in range(nopen[d]):
            j = buf[off[d] + i]
            for w in range(Wm):
                u = mem[j, w]
                if u >= 0:
                    cnt[u] += 1
        g0, cmin = -1, C + 1
        for u in range(n):
            if _has(unc[d], u) and cnt[u] < cmin:
                cmin, g0 = cnt[u], u
        if cmin == 0:                          # a market nothing fits
            if d == 0:
                break
            d -= 1
            continue
        coff[d] = coff[d - 1] + ncand[d - 1] if d > 0 else 0
        need = coff[d] + nopen[d]
        if need > cbuf.size:
            nc = np.empty(2 * need, dtype=np.int64)
            nc[:cbuf.size] = cbuf
            cbuf = nc
        m = 0
        for i in range(nopen[d]):
            j = buf[off[d] + i]
            if _has(gm[j], g0):
                rcj = clo[j]
                for w in range(Wm):
                    uu = mem[j, w]
                    if uu >= 0:
                        rcj -= pib[uu]
                keyb[m] = rcj
                cbuf[coff[d] + m] = j
                m += 1
        order = np.argsort(keyb[:m], kind="mergesort")
        tmp = cbuf[coff[d]:coff[d] + m].copy()
        for i in range(m):
            cbuf[coff[d] + i] = tmp[order[i]]
        ncand[d] = m
    prog[P_NODES] = nodes
    prog[P_UPPER] = U
    prog[P_LOWEST] = lowest
    return status, U, design[:dsize].copy()


def _limit(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer; got {value!r}")
    return int(value)


def search(mem, weather, kpi, n, cap, mu, upper, pi, pi_k, slack_k, node_limit=NODE_LIMIT, iterations=None,
           stop=None, progress=None):
    """The capped tree over the columns ``mem`` (``column_arrays``) of ``n`` markets: the exact cover of least
    weather among those whose sales are within ``cap`` and whose weather is below ``upper`` (``math.inf`` for
    any), on the cost weather + ``mu`` sales from the cover multipliers ``pi``, with the sales cut from the
    multipliers ``pi_k`` and their slack ``slack_k`` (``cover_duals`` of the sales, or any multipliers with
    ``slack_of``). The answer is the same for every ``mu`` >= 0, ``pi`` and ``pi_k``; they decide the nodes.

    Returns ``status`` ("proved"; "node_limit" after ``node_limit`` nodes; "stopped" once ``stop``, an int8
    array of one entry another thread may set, is nonzero), ``design`` (rows of ``mem``, empty when no cover
    was kept), ``weather`` (an upper bound on the design's, ``upper`` with none), ``lower`` (at most the least
    weather of a cover within the cap or ``upper``, whichever is less, when proved; -inf otherwise) and the
    counts: ``nodes``, ``designs`` reached, ``over_cap`` among them, ``improvements``, ``sales_cuts``,
    ``bound_cuts`` and ``work`` (group visits). ``progress``, an array of ``PROGRESS`` floats, receives the
    counts while the tree runs (every 1,024 nodes) and when it ends."""
    mem = np.ascontiguousarray(mem, dtype=np.int64)
    weather, kpi = np.ascontiguousarray(weather, float), np.ascontiguousarray(kpi, float)
    pi, pi_k = np.ascontiguousarray(pi, float), np.ascontiguousarray(pi_k, float)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be a positive integer; got {n!r}")
    if mem.ndim != 2 or weather.shape != (mem.shape[0],) or kpi.shape != (mem.shape[0],):
        raise ValueError("weather and kpi must hold one cost for each of the columns of mem")
    if pi.shape != (n,) or pi_k.shape != (n,) or (mem.size and mem.max() >= n):
        raise ValueError(f"pi and pi_k must hold one multiplier for each of the {n} markets the columns cover")
    if not (math.isfinite(mu) and mu >= 0.0):
        raise ValueError(f"mu must be finite and non-negative; got {mu}")
    if not math.isfinite(cap):
        raise ValueError(f"cap must be finite; got {cap}")
    if math.isnan(upper):
        raise ValueError("upper must be a number or math.inf")
    if not (math.isfinite(slack_k) and slack_k >= 0.0):
        raise ValueError(f"slack_k must be finite and non-negative; got {slack_k}")
    node_limit = _limit("node_limit", node_limit)
    steps = vtree.ITERATIONS if iterations is None else _limit("iterations", iterations)
    if stop is None:
        stop = np.zeros(1, dtype=np.int8)
    elif not (isinstance(stop, np.ndarray) and stop.dtype == np.int8 and stop.shape == (1,)):
        raise ValueError("stop must be an int8 array of one entry")
    prog = np.zeros(PROGRESS) if progress is None else progress
    prog[:] = 0.0
    prog[P_UPPER] = upper
    prog[P_LOWEST] = math.inf
    if mem.shape[0] == 0:
        status, U, design = 0, float(upper), np.zeros(0, dtype=np.int64)
    else:
        cost = weather + mu * kpi
        clo = cost - (_gam(3) * (np.abs(weather) + mu * np.abs(kpi)) + _ETA)
        epi = _gam(2 * n + 2) * 2.0 * float(np.abs(pi_k).sum())
        status, U, design = _tree(mem, vtree._group_masks(mem, vtree._words(n)), clo, kpi, weather, pi_k,
                                  float(slack_k), epi, float(cap), float(mu), float(upper), int(n), pi, int(steps),
                                  node_limit, prog, float(vtree.PRICING_KAPPA), stop, *vtree._step_rules())
    return {"status": _STATUS[status], "design": design, "weather": float(U),
            "lower": float(min(U, prog[P_LOWEST])) if status == 0 else -math.inf,
            "nodes": int(prog[P_NODES]), "designs": int(prog[P_DESIGNS]), "over_cap": int(prog[P_OVER]),
            "improvements": int(prog[P_IMPROVED]), "sales_cuts": int(prog[P_SALES_CUTS]),
            "bound_cuts": int(prog[P_BOUND_CUTS]), "work": int(prog[P_WORK])}


def _time_limit(time_limit):
    if time_limit is not None and not time_limit > 0:
        raise ValueError("time_limit must be positive")


def _sums(x, rows):
    """The sum of x over ``rows`` and its outward bounds (lower, value, upper)."""
    v, a = float(x[rows].sum()), float(np.abs(x[rows]).sum())
    return float(_low(v, a, len(rows))), v, float(_up(v, a, len(rows)))


def _jitter(pi, rng, scale=JITTER):
    """The multipliers ``pi`` each moved by a draw of ``rng``, uniform within ``scale`` times their level (the
    mean of their absolute values, 1 when all are zero), so a multiplier at zero moves like the others. The tree's
    answer is the same on any multipliers; the draw changes the order near-tied children are taken in."""
    pi = np.asarray(pi, float)
    size = np.abs(pi)
    level = float(size.mean()) if size.any() else 1.0
    return pi + scale * level * rng.uniform(-1.0, 1.0, pi.shape)


def popmusic(mem, weather, kpi, n, cap, mu, design, paths, pi, pi_k, slack_k, *, alpha=ALPHA, delta=DELTA,
             sub_limit=SUB_LIMIT, tries=TRIES, seed=pm.SEED, trace=None, time_limit=None, clock=None,
             stop=None):
    """POPMUSIC under the cap from ``design`` (rows of ``mem``, an exact cover within ``cap``), on the library's
    schedule (``mlsynth.utils.pangeo_helpers.popmusic``): passes at ``alpha`` markets a cluster, then ``delta``
    more each pass while a cluster is smaller than the arm; in a pass every group seeds one cluster
    (``popmusic.cluster`` on the centroids of ``paths``, one row a market), the seeds drawn at random by ``seed``
    from the groups that have not seeded one at this size; a cluster searched before is skipped. Each cluster's
    markets are re-covered by ``search`` over the columns inside them, within the sales the rest of the design
    leaves under the cap and below the weather of the cluster's groups, in up to ``tries`` tries of at most
    ``sub_limit`` nodes each: the first on ``pi``, each later one on ``pi`` moved by a draw (``_jitter``, from a
    generator spawned off ``seed``, so the clusters are drawn as one try draws them), ending at the first try
    that proves the cluster or returns a cover. A cover found replaces the cluster's groups, so the design stays
    within the cap and its weather only falls. ``time_limit`` (seconds by ``clock``, ``time.perf_counter`` by
    default) is checked before each cluster's search. ``stop`` (an int8 array of one entry; a nonzero entry ends
    the finder) is checked there and by each search as it runs: a search stopped in flight is not tried again,
    and a cover it had reached is kept.

    Returns ``design``, its ``weather`` and ``sales``, ``moves`` (clusters searched), ``tries`` and ``nodes``
    (over all of them), ``improved`` (covers taken), ``passes`` completed, ``skipped`` clusters and ``stopped``
    (None, "time_limit" or "stopped", by the flag). ``trace`` receives one "try" event a try, one "move" event a
    cluster and one "pass" event a pass."""
    alpha, delta, sub_limit = _limit("alpha", alpha), _limit("delta", delta), _limit("sub_limit", sub_limit)
    tries = _limit("tries", tries)
    if alpha < 2 or delta < 1 or tries < 1:
        raise ValueError(f"alpha must be at least 2, delta at least 1 and tries at least 1; got {alpha}, {delta} "
                         f"and {tries}")
    _time_limit(time_limit)
    paths = np.asarray(paths, float)
    if paths.ndim != 2 or paths.shape[0] != n:
        raise ValueError(f"paths must hold one row for each of the {n} markets")
    des = [int(j) for j in design]
    if sorted(int(u) for j in des for u in mem[j] if u >= 0) != list(range(n)):
        raise ValueError("the start design is not an exact cover of the markets")
    if _sums(kpi, des)[2] > cap:
        raise ValueError(f"the start design's sales are over the cap {cap}")
    clock = time.perf_counter if clock is None else clock
    start = clock()
    rng = np.random.default_rng(seed)
    draws = rng.spawn(1)[0]                    # the tries' own stream: the clusters' draws are left as they were
    size = (mem >= 0).sum(1)
    seen = set()
    moves = improved = passes = skipped = ran = nodes = 0
    stopped = None
    dim = alpha
    while dim < n and stopped is None:
        seeded, trees, skips, better = set(), 0, 0, False
        while True:
            todo = [g for g in range(len(des)) if des[g] not in seeded]
            if not todo:
                break
            g = int(rng.choice(todo))
            seeded.add(des[g])
            cen = np.array([paths[mem[j][mem[j] >= 0]].mean(0) for j in des])
            pick = pm.cluster(cen, [int(size[j]) for j in des], g, dim)
            key = frozenset(des[i] for i in pick)
            if key in seen:                    # searched before (a cluster holds at most dim < n markets)
                skips += 1
                continue
            if time_limit is not None and clock() - start >= time_limit:
                stopped = "time_limit"
                break
            if stop is not None and stop[0] != 0:
                stopped = "stopped"
                break
            seen.add(key)
            t0 = time.perf_counter()
            inside = [des[i] for i in pick]
            rest = [j for j in des if j not in key]
            lab = -np.ones(n, dtype=np.int64)
            units = np.unique(mem[inside][mem[inside] >= 0])
            lab[units] = np.arange(units.size)
            sub = np.flatnonzero(((mem < 0) | (lab[mem] >= 0)).all(1))
            used = _sums(kpi, rest)[2] if rest else 0.0
            room = cap - used
            room = room - (_gam(2) * (abs(cap) + abs(used)) + _ETA)
            inner, below = np.where(mem[sub] >= 0, lab[mem[sub]], -1), _sums(weather, inside)[0]
            moves += 1
            trees += 1
            placed = 0
            for attempt in range(tries):
                t1 = time.perf_counter()
                res = search(inner, weather[sub], kpi[sub], int(units.size), room, mu, below,
                             pi[units] if attempt == 0 else _jitter(pi[units], draws), pi_k[units], slack_k,
                             node_limit=sub_limit, stop=stop)
                took = len(res["design"]) > 0
                placed += res["nodes"]
                if trace is not None:
                    trace({"event": "try", "move": moves, "try": attempt, "nodes": res["nodes"],
                           "status": res["status"], "improved": took, "weather": res["weather"],
                           "sales_cuts": res["sales_cuts"], "bound_cuts": res["bound_cuts"],
                           "designs": res["designs"], "seconds": time.perf_counter() - t1})
                if took or res["status"] in ("proved", "stopped"):
                    break
            ran += attempt + 1
            nodes += placed
            if took:
                des = rest + [int(sub[j]) for j in res["design"]]
                improved += 1
                better = True
            if trace is not None:
                trace({"event": "move", "move": moves, "dim": dim, "markets": int(units.size),
                       "markets_list": [int(u) for u in units], "columns": int(sub.size), "nodes": placed,
                       "tries": attempt + 1, "status": res["status"], "improved": took,
                       "weather": _sums(weather, des)[1],
                       "sales_left": float(room), "sales_cuts": res["sales_cuts"],
                       "bound_cuts": res["bound_cuts"], "designs": res["designs"],
                       "seconds": time.perf_counter() - t0})
            if res["status"] == "stopped":     # the flag, raised while the search ran
                stopped = "stopped"
                break
        skipped += skips
        if stopped is None:
            passes += 1
            if trace is not None:
                trace({"event": "pass", "dim": dim, "trees": trees, "skipped": skips, "improved": better,
                       "weather": _sums(weather, des)[1], "sales": _sums(kpi, des)[1]})
        dim += delta
    return {"design": np.array(des, dtype=np.int64), "weather": _sums(weather, des)[1],
            "sales": _sums(kpi, des)[1], "moves": moves, "tries": ran, "nodes": nodes, "improved": improved,
            "passes": passes, "skipped": skipped, "stopped": stopped}


def _rows_of(table, index):
    """Each column's row among ``index`` (columns of the table), by its markets and its first half."""
    return {(tuple(sorted(table["members"][j])), tuple(sorted(table["side_a"][j]))): i for i, j in enumerate(index)}


def _positions(row, design):
    """The rows of a design's groups (dicts with their halves), None when a group is not among the rows."""
    out = []
    for g in design:
        m, sa, sb = (tuple(sorted(int(u) for u in g[k])) for k in ("members", "side_a", "side_b"))
        i = row.get((m, sa), row.get((m, sb)))
        if i is None:
            return None
        out.append(i)
    return np.array(out, dtype=np.int64)


def solve(S, W, table, cap, *, node_limit=NODE_LIMIT, time_limit=None, alpha=ALPHA, delta=DELTA,
          sub_limit=SUB_LIMIT, tries=TRIES, deep_limit=DEEP_LIMIT, seed=pm.SEED, trace=None, clock=None,
          progress=None):
    """The budget arm of the sales rows ``S`` and weather rows ``W`` (``table`` their ``column_table``) under
    ``cap``: the root over the groups ``cover_branch``'s filter keeps (its envelope's
    multiplier, bound and design under the cap; ``covariate_paths.OverCap`` when no cover is within the cap), then ``popmusic`` from that design,
    then ``search`` from the finder's design over every column of the kept groups, placing at most
    ``node_limit`` nodes, on a thread of its own while a second ``popmusic`` pass of one try of ``deep_limit``
    nodes a cluster runs on the calling thread (module docstring, "Deep pass"; None for no such pass, and then
    one thread works at a time). A proof that ends proved stops the pass; a pass that lowers the design stops the
    proof, which runs once more from the better of the pass's design and its own. ``time_limit`` (seconds by
    ``clock``) covers the finder, the pass and the proof: the finder stops between clusters, and the pass and the
    proof are stopped where they stand.

    Returns ``status`` ("proved", "node_limit" or "time_limit"), ``stopped`` (None when proved, else the
    status), the ``design`` (groups with their halves), its ``weather`` and ``sales``, ``bound`` (the proof's
    lower bound when proved, the root's otherwise), ``gap`` (relative), and the stages' own numbers:
    ``proof_runs`` (1 or 2, 0 with no time for one), ``proof_nodes`` of the last run and ``proof_nodes_all`` of
    both, ``proof_seconds`` from the first run's start to the last one's end, and the pass's ``deep_seconds``
    within them. The status, the design's weather when proved and the bound do not depend on which of the two
    threads ends first; the pass's counts and a stopped proof's do.
    ``trace`` receives a "root" event, the finder's events, the pass's events (each with ``deep`` True, a
    "deep" event at its end) and a "proof" event a run; ``progress`` is the proof tree's (``search``), written
    from the proof's thread."""
    _time_limit(time_limit)
    node_limit = _limit("node_limit", node_limit)
    deep_limit = None if deep_limit is None else _limit("deep_limit", deep_limit)
    S, W = np.asarray(S, float), np.asarray(W, float)
    n = S.shape[0]
    clock = time.perf_counter if clock is None else clock
    start, t0 = clock(), time.perf_counter()
    groups = cb.budget_groups(table, cap)
    a = column_arrays(table, groups)
    mem, weather, kpi = a["mem"], a["weather"], a["kpi"]
    try:
        first = cb.warm_node(S, W, table, cap, groups=groups)((), None, math.inf)
    except cb.Infeasible as exc:               # the filter left some market without a group
        raise cp.OverCap(f"no cover keeps its sales cost within the cap {cap}") from exc
    design = _positions(_rows_of(table, a["index"]), first["incumbent"])
    mu, root_bound, detail = float(first["mu"]), float(first["bound"]), first["subproblems"]
    pi, _ = cover_duals(weather + mu * kpi, mem, n)
    pi_k, slack_k = cover_duals(kpi, mem, n)
    Sc, Wc = S - S.mean(1, keepdims=True), W - W.mean(1, keepdims=True)
    paths = np.hstack([math.sqrt(mu) * Sc, Wc])
    root_seconds = time.perf_counter() - t0
    root_weather = _sums(weather, design)[1]
    if trace is not None:
        trace({"event": "root", "mu": mu, "bound": root_bound, "weather": root_weather,
               "sales": _sums(kpi, design)[1], "columns": int(mem.shape[0]), "kept_groups": len(groups),
               "detail": detail, "slack_k": slack_k, "seconds": root_seconds})

    def left():
        return None if time_limit is None else time_limit - (clock() - start)
    t0 = time.perf_counter()
    found = {"design": design, "weather": root_weather, "moves": 0, "tries": 0, "nodes": 0, "improved": 0,
             "stopped": None}
    remaining = left()
    if remaining is None or remaining > 0:
        found = popmusic(mem, weather, kpi, n, cap, mu, design, paths, pi, pi_k, slack_k, alpha=alpha,
                         delta=delta, sub_limit=sub_limit, tries=tries, seed=seed, trace=trace, time_limit=remaining,
                         clock=clock)
    finder_seconds = time.perf_counter() - t0
    design = found["design"]
    t0 = time.perf_counter()
    proof = {"status": "stopped", "nodes": 0, "improvements": 0, "design": design[:0], "lower": -math.inf}
    deep = {"weather": float(found["weather"]), "moves": 0, "nodes": 0, "improved": 0, "stopped": None,
            "seconds": 0.0}
    runs = placed = 0
    late = threading.Event()                   # set when a run's timer ends it at the time limit

    def run(start_design, remaining, beside=None):
        """One proof from ``start_design`` on a thread of its own, stopped after ``remaining`` seconds, while
        ``beside`` (given the flag raised when the proof ends proved or the time is up) runs on this one; a
        ``beside`` that returns a lowered design, or fails, stops the proof. Returns the proof and what
        ``beside`` returned."""
        halt, over, box = np.zeros(1, dtype=np.int8), np.zeros(1, dtype=np.int8), {}

        def expire():                          # the time limit: the proof and ``beside`` stop where they stand
            late.set()
            halt[0] = 1
            over[0] = 1

        def work():
            try:
                box["proof"] = search(mem, weather, kpi, n, cap, mu, _sums(weather, start_design)[2], pi, pi_k,
                                      slack_k, node_limit=node_limit, stop=halt, progress=progress)
                if box["proof"]["status"] == "proved":
                    over[0] = 1
            except BaseException as exc:       # raised again on the calling thread, below
                box["error"] = exc
                over[0] = 1
        worker = threading.Thread(target=work, daemon=True)
        timer = None if remaining is None else threading.Timer(remaining, expire)
        if timer is not None:
            timer.daemon = True
            timer.start()
        worker.start()
        out, lowered = None, beside is not None
        try:
            if beside is not None:
                out = beside(over, remaining)
                lowered = out["improved"] > 0
        finally:
            if lowered:
                halt[0] = 1
            worker.join()
            if timer is not None:
                timer.cancel()
        if "error" in box:
            raise box["error"]
        return box["proof"], out

    def deepen(over, remaining):
        t1 = time.perf_counter()
        out = popmusic(mem, weather, kpi, n, cap, mu, design, paths, pi, pi_k, slack_k, alpha=alpha, delta=delta,
                       sub_limit=deep_limit, tries=1, seed=seed, time_limit=remaining, clock=clock, stop=over,
                       trace=None if trace is None else lambda e: trace({**e, "deep": True}))
        out = {**out, "seconds": time.perf_counter() - t1}
        if out["stopped"] == "stopped" and late.is_set():
            out["stopped"] = "time_limit"
        if trace is not None:
            trace({"event": "deep", "deep": True, **{k: v for k, v in out.items() if k != "design"}})
        return out

    remaining = left()
    if remaining is None or remaining > 0:
        proof, out = run(design, remaining, None if deep_limit is None else deepen)
        runs, placed = 1, proof["nodes"]
        if out is not None:
            deep = out
        if proof["status"] != "proved" and deep["improved"] > 0:
            first, design = proof, deep["design"]
            if len(first["design"]) and _sums(weather, first["design"])[1] < _sums(weather, design)[1]:
                design = first["design"]
            if trace is not None:
                trace({**{k: v for k, v in first.items() if k != "design"}, "event": "proof", "run": 1,
                       "seconds": time.perf_counter() - t0, "weather": _sums(weather, design)[1],
                       "bound": root_bound})
            proof = {"status": "stopped", "nodes": 0, "improvements": 0, "design": design[:0], "lower": -math.inf}
            remaining = left()
            if remaining is None or remaining > 0:
                proof, _ = run(design, remaining)
                runs, placed = 2, placed + proof["nodes"]
    if len(proof["design"]):
        design = proof["design"]
    proof_seconds = time.perf_counter() - t0
    status = {"proved": "proved", "node_limit": "node_limit", "stopped": "time_limit"}[proof["status"]]
    weather_d, sales_d = _sums(weather, design)[1], _sums(kpi, design)[1]
    bound = max(root_bound, proof["lower"]) if status == "proved" else root_bound
    if trace is not None:
        trace({"event": "proof", "run": max(runs, 1), "seconds": proof_seconds, "weather": weather_d, "bound": bound,
               **{k: v for k, v in proof.items() if k != "design"}})
    return {"status": status, "stopped": None if status == "proved" else status, "weather": weather_d,
            "sales": sales_d, "bound": bound, "gap": max(0.0, (weather_d - bound) / abs(weather_d)),
            "design": [{k: list(table[k][a["index"][j]]) for k in ("members", "side_a", "side_b")} for j in design],
            "mu": mu, "columns": int(mem.shape[0]), "kept_groups": len(groups), "root_bound": root_bound,
            "root_weather": root_weather, "root_seconds": root_seconds, "finder_seconds": finder_seconds,
            "finder_weather": float(found["weather"]), "finder_moves": found["moves"],
            "finder_tries": found["tries"], "finder_nodes": found["nodes"],
            "finder_improved": found["improved"], "finder_stopped": found["stopped"],
            "deep_limit": deep_limit, "deep_seconds": deep["seconds"], "deep_weather": float(deep["weather"]),
            "deep_moves": deep["moves"], "deep_nodes": deep["nodes"], "deep_improved": deep["improved"],
            "deep_stopped": deep["stopped"], "proof_runs": runs, "proof_nodes_all": placed,
            "proof_seconds": proof_seconds, "proof_nodes": proof["nodes"],
            "proof_improved": proof["improvements"], "seconds": root_seconds + finder_seconds + proof_seconds}
