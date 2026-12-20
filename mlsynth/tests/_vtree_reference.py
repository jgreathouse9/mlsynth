"""The volume step of the volume tree (:mod:`mlsynth.utils.pangeo_helpers.vtree`) written plainly, as the reference
the tests hold the library's step to, and the call that runs the library's step on the same inputs.

``dense_volume`` is the step as it stood before its passes were cut down: the residual of the averaged primal and
the average's update pass over every open group, each unit loop runs over every unit and tests the unit's bit in the
mask of the units left, the members are read with their padding (-1) skipped, and the pricing is the two passes
the library still makes (every open group, or the active list of the last such pass), each its own function. It
is the step of ``mlsynth/utils/pangeo_helpers/vtree.py`` at commit 4b7e6471 with its support list taken out, as
``test_pangeo_vtree_support.py`` held it, with the step-size rules (the first step factor, the factor a green step
raises it by, the factor a run of red steps cuts it by, and the run's length) taken as arguments.

``library_volume`` runs :func:`vtree._volume` on the arguments ``dense_volume`` takes: it pads the members with the
dummy unit, lists the units left, and sizes the unit arrays for the dummy, then returns the outputs on the real
units.
"""
from __future__ import annotations

import numpy as np

from mlsynth.utils.pangeo_helpers import cover, vtree
from mlsynth.utils.pangeo_helpers.vtree import _has, _may_skip, njit

BIG = np.iinfo(np.int64).max

#: The step-size rules of Barahona and Anbil (Discrete Applied Mathematics 118 (2002) 3-11, p. 8), which the tree
#: used until its rules were measured: (first factor, raise, cut, red run).
PAPER_RULES = (0.1, 1.1, 0.66, 20)


def library_rules():
    """The rules the library's search hands its tree, read now."""
    return vtree._step_rules()


@njit
def price(mem, clo, opn, o0, no, pi, s, uncm, n, kk, xt):
    """z(pi, s) over the open groups ``opn[o0:o0+no]`` and the box minimiser xt (1 where the reduced cost is
    negative)."""
    z = s * kk
    for u in range(n):
        if _has(uncm, u):
            z += pi[u]
    W = mem.shape[1]
    for i in range(no):
        j = opn[o0 + i]
        rc = clo[j] - s
        for w in range(W):
            u = mem[j, w]
            if u >= 0:
                rc -= pi[u]
        if rc < 0.0:
            z += rc
            xt[i] = 1.0
        else:
            xt[i] = 0.0
    return z


@njit
def resid(mem, opn, o0, no, x, uncm, n, kk, r):
    """r = 1 - A x on the units left (0 elsewhere); returns kk - sum(x)."""
    for u in range(n):
        r[u] = 1.0 if _has(uncm, u) else 0.0
    tot = 0.0
    W = mem.shape[1]
    for i in range(no):
        xi = x[i]
        if xi != 0.0:
            tot += xi
            j = opn[o0 + i]
            for w in range(W):
                u = mem[j, w]
                if u >= 0:
                    r[u] -= xi
    return kk - tot


@njit
def price_full(mem, clo, opn, o0, no, pi, s, uncm, n, kk, xt, r, rcv, act, delta, pf):
    """``price`` and ``resid`` of its minimiser in one pass over every open group: ``(z, kk - sum xt, count, cmax,
    pimax)``, each group's reduced cost in ``rcv`` and in ``act[:count]`` the positions of those below ``delta``."""
    z = s * kk
    pimax = 0.0
    for u in range(n):
        pf[u] = pi[u]
        pimax = max(pimax, abs(pi[u]))
        if _has(uncm, u):
            z += pi[u]
            r[u] = 1.0
        else:
            r[u] = 0.0
    W = mem.shape[1]
    tot = 0.0
    na = 0
    cmax = 0.0
    for i in range(no):
        j = opn[o0 + i]
        cmax = max(cmax, abs(clo[j]))
        rc = clo[j] - s
        for w in range(W):
            u = mem[j, w]
            if u >= 0:
                rc -= pi[u]
        rcv[i] = rc
        if rc < delta:
            act[na] = i
            na += 1
        if rc < 0.0:
            z += rc
            xt[i] = 1.0
            tot += 1.0
            for w in range(W):
                u = mem[j, w]
                if u >= 0:
                    r[u] -= 1.0
        else:
            xt[i] = 0.0
    return z, kk - tot, na, cmax, pimax


@njit
def price_act(mem, clo, opn, o0, na, pi, s, uncm, n, kk, xt, r, act):
    """``price_full`` over the positions ``act[:na]`` only: ``(z, kk - sum xt)`` and ``r``."""
    z = s * kk
    for u in range(n):
        if _has(uncm, u):
            z += pi[u]
            r[u] = 1.0
        else:
            r[u] = 0.0
    W = mem.shape[1]
    tot = 0.0
    for q in range(na):
        i = act[q]
        j = opn[o0 + i]
        rc = clo[j] - s
        for w in range(W):
            u = mem[j, w]
            if u >= 0:
                rc -= pi[u]
        if rc < 0.0:
            z += rc
            xt[i] = 1.0
            tot += 1.0
            for w in range(W):
                u = mem[j, w]
                if u >= 0:
                    r[u] -= 1.0
        else:
            xt[i] = 0.0
    return z, kk - tot


@njit
def dense_volume(mem, clo, opn, o0, no, uncm, n, kk, pi0, s0, target, T,
                 pib, xt, xbar, v, r0, r1, pit, rcv, act, pf, kappa, lam0, green, red, nred):
    """The volume step with its passes over every open group and every unit; returns (sigma, steps, priced)."""
    W = mem.shape[1]
    for u in range(n):
        pib[u] = pi0[u] if _has(uncm, u) else 0.0
    sb = s0 if kk > 0 else 0.0
    zb = price(mem, clo, opn, o0, no, pib, sb, uncm, n, kk, xt)
    priced = no
    fixed_target = np.isfinite(target)
    if fixed_target and zb >= target:
        return sb, 0, priced
    tg = target if fixed_target else zb + 0.05 * abs(zb) + 1e-12
    for i in range(no):
        xbar[i] = xt[i]
    lam, uu, reds = lam0, 0.1, 0
    z_check = zb
    steps = 0
    delta = 0.0
    sf, pfmax, cmax = 0.0, 0.0, 0.0
    na = 0
    sprev = sb
    for u in range(n):
        pf[u] = pib[u]
        r0[u] = pib[u]
    for t in range(1, T + 1):
        steps = t
        vs = resid(mem, opn, o0, no, xbar, uncm, n, kk, v)
        if kk <= 0 or (sb <= 0.0 and vs < 0.0):
            vs = 0.0
        norm = vs * vs
        for u in range(n):
            norm += v[u] * v[u]
        if norm <= 0.0:
            break
        st_ = lam * (tg - zb) / norm
        for u in range(n):
            pit[u] = pib[u] + st_ * v[u] if _has(uncm, u) else 0.0
        sgt = max(sb + st_ * vs, 0.0) if kk > 0 else 0.0
        mv, mf, ptmax = 0.0, 0.0, 0.0
        for u in range(n):
            mv = max(mv, abs(pit[u] - r0[u]))
            mf = max(mf, abs(pit[u] - pf[u]))
            ptmax = max(ptmax, abs(pit[u]))
            r0[u] = pit[u]
        move = W * mv + abs(sgt - sprev)
        sprev = sgt
        if _may_skip(W, mf, abs(sgt - sf), delta, cmax, pfmax, sf, ptmax, sgt):
            zt, vt = price_act(mem, clo, opn, o0, na, pit, sgt, uncm, n, kk, xt, r1, act)
            priced += na
        else:
            delta = kappa * move
            zt, vt, na, cmax, pfmax = price_full(mem, clo, opn, o0, no, pit, sgt, uncm, n, kk, xt, r1, rcv, act,
                                                 delta, pf)
            priced += no
            sf = sgt
        num, den = 0.0, 0.0
        for u in range(n):
            dd = r1[u] - v[u]
            num -= v[u] * dd
            den += dd * dd
        a = num / den if den > 0.0 else uu
        a = min(max(a, uu / 10.0), uu)
        for i in range(no):
            xbar[i] = a * xt[i] + (1.0 - a) * xbar[i]
        if zt > zb:
            d = 0.0
            for u in range(n):
                d += v[u] * r1[u]
            if d >= 0.0:
                lam = min(lam * green, 2.0)
            for u in range(n):
                pib[u] = pit[u]
            sb, zb, reds = sgt, zt, 0
            if not fixed_target and zb > 0.95 * tg:
                tg = zb + 0.05 * abs(zb) + 1e-12
        else:
            reds += 1
            if reds >= nred and lam >= 0.0005:
                lam *= red
                reds = 0
        if t % 100 == 0:
            if zb < z_check + 0.01 * abs(z_check):
                uu = max(uu / 2.0, 1e-5)
            z_check = zb
        if fixed_target and zb >= target:
            break
    return sb, steps, priced


def _opened(mem, n, units, opn, o0, no):
    C = mem.shape[0]
    opn = np.arange(C, dtype=np.int64) if opn is None else np.asarray(opn, dtype=np.int64)
    no = C if no is None else int(no)
    uncm = vtree._mask_of(np.arange(n) if units is None else units, vtree._words(n))
    return opn, int(o0), no, uncm


def run_dense(mem, clo, n, kk, pi0, s0, target, T, kappa=vtree.PRICING_KAPPA, units=None, opn=None, o0=0, no=None,
              rules=PAPER_RULES):
    """``dense_volume`` on fresh work arrays; returns its outputs and the work arrays it writes, by name."""
    C = mem.shape[0]
    opn, o0, no, uncm = _opened(mem, n, units, opn, o0, no)
    out = dict(pib=np.zeros(n), xt=np.zeros(C), xbar=np.zeros(C), v=np.zeros(n), r0=np.zeros(n), r1=np.zeros(n),
               pit=np.zeros(n), rcv=np.zeros(C), act=np.zeros(C, dtype=np.int64), pf=np.zeros(n))
    s, steps, priced = dense_volume(mem, clo, opn, o0, no, uncm, n, kk, pi0, s0, float(target), int(T),
                                    out["pib"], out["xt"], out["xbar"], out["v"], out["r0"], out["r1"], out["pit"],
                                    out["rcv"], out["act"], out["pf"], float(kappa), float(rules[0]),
                                    float(rules[1]), float(rules[2]), int(rules[3]))
    out.update(sigma=s, steps=steps, priced=priced)
    return out


def run_library(mem, clo, n, kk, pi0, s0, target, T, kappa=vtree.PRICING_KAPPA, units=None, opn=None, o0=0, no=None,
                rules=PAPER_RULES, marks=None, packed=None):
    """:func:`vtree._volume` on the inputs of ``run_dense``; returns its outputs, and its work arrays on the real
    units, by name, with the dummy unit's entries under ``dummy`` and the units left under ``left``. The work arrays
    hold garbage on entry (NaN, or -7 in the integer ones), as the tree's arrays do from one node to the next,
    except the support marks, which are zero (or ``marks`` when given). ``packed`` picks the layout (the library's
    choice, :func:`vtree._packs`, when None; forcing it past :data:`vtree.PACKED_MAX_UNITS` units raises, since a
    place would overflow its 16 bits unchecked), handed to the step as its layout tokens (:func:`vtree._layout`);
    in the packed layout the arrays indexed by place are read back by unit, a covered unit's entry from place m, and
    the group's places past its first four go four to a word in ``cx``."""
    C = mem.shape[0]
    opn, o0, no, uncm = _opened(mem, n, units, opn, o0, no)
    memp = vtree._padded(np.ascontiguousarray(mem, dtype=np.int64), n)
    kp = bool(vtree._packs(memp.shape[1], n)) if packed is None else bool(packed)
    if kp and n > vtree.PACKED_MAX_UNITS:     # a place is 16 bits, unchecked
        raise ValueError(f"the packed layout holds at most 65,535 units; these are {n}")
    ul = np.full(n, -1, dtype=np.int64)
    m = vtree._units_left(uncm, n, ul)
    w = {key: np.full(n + 1, np.nan) for key in ("pib", "v", "vn", "r0", "r1", "pit", "pf", "pic")}
    xt, xbar, negv, cc = np.full(C, np.nan), np.full(C, np.nan), np.full(C, np.nan), np.full(C, np.nan)
    act, actj = np.full(C, -7, dtype=np.int64), np.full(C, -7, dtype=np.int64)
    sup, supj = np.full(C, -7, dtype=np.int64), np.full(C, -7, dtype=np.int64)
    newp, negp = np.full(C, -7, dtype=np.int64), np.full(C, -7, dtype=np.int64)
    cm, pos = np.full(C, 7, dtype=np.uint64), np.full(n + 1, -7, dtype=np.int64)
    cx = np.full((C, max(memp.shape[1] - 1, 0) // 4), 7, dtype=np.uint64)
    ins = np.zeros(C, dtype=np.int8) if marks is None else marks
    s, steps, priced = vtree._volume(memp, clo, opn, o0, no, ul, m, n, kk, np.ascontiguousarray(pi0, dtype=float),
                                     float(s0), float(target), int(T), w["pib"], xt, xbar, w["v"], w["vn"], w["r0"],
                                     w["r1"], w["pit"], act, actj, w["pf"], float(kappa), sup, supj, ins, newp, negp,
                                     negv, cc, cm, cx, w["pic"], pos, *((1, None) if kp else (None, 1)),
                                     float(rules[0]), float(rules[1]),
                                     float(rules[2]), int(rules[3]))
    left = ul[:m].copy()
    if kp:                                     # place q holds unit ul[q]; place m every covered unit and the dummy
        unit = {key: np.full(n, w[key][m]) for key in ("r1", "pit", "pf")}
        for key in unit:
            unit[key][left] = w[key][:m]
        dummy = {"pib": float(w["pib"][n]), "pit": float(w["pit"][m]), "pf": float(w["pf"][m])}
    else:
        unit = {key: w[key][:n].copy() for key in ("r1", "pit", "pf")}
        dummy = {key: float(w[key][n]) for key in ("pib", "pit", "pf")}
    out = dict(pib=w["pib"][:n].copy(), **unit)
    out.update(xt=xt, xbar=xbar, act=act, actj=actj, sigma=s, steps=steps, priced=priced, ins=ins, dummy=dummy,
               left=left, packed=kp, sup=sup, supj=supj, cc=cc, cm=cm, cx=cx, pos=pos, pic=w["pic"])
    return out


def same_step(lib, ref, no):
    """The library's step and the reference's agree bit for bit: the multipliers, sigma, the steps and groups
    priced and the last minimiser, and, once a step has been taken, the last trial point and its residual, the point
    of the last full pass and the average. Before a step (no steps, or a target met by the first pricing) the step
    leaves those work arrays as it found them, which differ between the two calls. The residual of the average
    (``v``) is not compared: the library's step keeps it in two arrays it swaps every step, so which of the caller's
    arrays holds it on return depends on the parity of the steps. The trial point's residual (``r1``) is compared
    on the units left, the only entries a step reads: a covered unit's is a sum over groups a node never holds
    open, kept per unit by the reference and at one place for every covered unit in the packed layout."""
    assert np.array_equal(lib["pib"], ref["pib"]), "the step changed pib"
    assert np.array_equal(lib["xt"][:no], ref["xt"][:no]), "the step changed xt"
    assert (lib["sigma"], lib["steps"], lib["priced"]) == (ref["sigma"], ref["steps"], ref["priced"])
    assert not lib["ins"].any(), "the support marks are clear when the step returns"
    assert lib["dummy"]["pib"] == 0.0, "the dummy unit carries no multiplier"
    if lib["steps"] > 0:
        for key in ("pf", "pit"):
            assert np.array_equal(lib[key], ref[key]), f"the step changed {key}"
        left = lib["left"]
        assert np.array_equal(lib["r1"][left], ref["r1"][left]), "the step changed r1 on the units left"
        assert np.array_equal(lib["xbar"][:no], ref["xbar"][:no]), "the step changed xbar"
        assert lib["dummy"]["pit"] == lib["dummy"]["pf"] == 0.0, "the dummy unit's trial multiplier is zero"


class _Stop(Exception):
    pass


def replay_tree(pool, root, keep, k, best_up, T, fix, node_limit=BIG, work_limit=BIG, kappa=vtree.PRICING_KAPPA,
                rules=None):
    """The volume tree's search without its covered-set table, depth first in Python, each node bounded by
    ``dense_volume`` under ``rules`` (the library's when None) and the library's bound pass; returns (stopped,
    best, sorted design positions, nodes, work), the work counted as :func:`vtree.search` counts it."""
    rules = library_rules() if rules is None else rules
    n = int(pool.unit_indices.size)
    mem = np.ascontiguousarray(pool.members[keep], dtype=np.int64)
    clo = np.ascontiguousarray(pool.cost_lo[keep], dtype=float)
    cup = np.ascontiguousarray(pool.cost_up[keep], dtype=float)
    C, W = mem.shape
    Wd = vtree._words(n)
    gm = vtree._group_masks(mem, Wd)
    pib, xt, xbar = np.empty(n), np.empty(C), np.empty(C)
    v, r0, r1, pit, pf = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    rcv, act, rcl = np.empty(C), np.empty(C, dtype=np.int64), np.empty(C)
    s = dict(nodes=0, work=0, best=float(best_up), design=[], lowest=np.inf)
    s["tgt"] = cover.gap_target(s["best"], 0.0, 0.0)

    def has(m, u):
        return bool((int(m[u >> 6]) >> (u & 63)) & 1)

    def node(d, opn, unc, pin, s_in, flo, fab, fup, fua, chosen):
        kk = k - d if k > d else 0
        f_lo = vtree._low(flo, fab, d)
        target = s["tgt"] - f_lo
        no = opn.size
        s_out, _, priced = dense_volume(mem, clo, opn, 0, no, unc, n, kk, pin, s_in, target, T, pib, xt, xbar, v,
                                        r0, r1, pit, rcv, act, pf, float(kappa), float(rules[0]),
                                        float(rules[1]), float(rules[2]), int(rules[3]))
        s["work"] += int(priced)
        L = vtree._bound_at(mem, clo, opn, 0, no, pib, s_out, unc, n, kk, rcl)
        s["work"] += no
        tot = L + f_lo
        tot = tot - (vtree._gam(2) * abs(tot) + vtree._ETA)
        if tot >= s["tgt"]:
            return
        pis, sig = pib.copy(), s_out
        if fix:
            kept = []
            for i in range(no):
                lo = rcl[i]
                if lo > 0.0:
                    tj = L + lo + f_lo
                    tj = tj - (vtree._gam(3) * (abs(L) + lo + abs(f_lo)) + vtree._ETA)
                    if tj >= s["tgt"]:
                        continue
                kept.append(opn[i])
            opn = np.asarray(kept, dtype=np.int64)
        cnt = np.zeros(n, dtype=np.int64)
        for j in opn:
            for u in mem[j]:
                if u >= 0:
                    cnt[u] += 1
        g0, cmin = -1, C + 1
        for u in range(n):
            if has(unc, u) and cnt[u] < cmin:
                cmin, g0 = cnt[u], u
        if cmin == 0:
            return
        cands = [j for j in opn if has(gm[j], g0)]
        keys = []
        for j in cands:
            rcj = clo[j]
            for u in mem[j]:
                if u >= 0:
                    rcj -= pis[u]
            keys.append(rcj)
        order = np.argsort(np.asarray(keys, dtype=float), kind="mergesort")
        for a in (cands[i] for i in order):
            if s["nodes"] >= node_limit or s["work"] >= work_limit:
                raise _Stop
            s["nodes"] += 1
            kid = unc & ~gm[a]
            if not kid.any():
                if d + 1 >= k:
                    picked = chosen + [a]
                    us = sum(cup[e] for e in picked)
                    ua = sum(abs(cup[e]) for e in picked)
                    ls = sum(clo[e] for e in picked)
                    la = sum(abs(clo[e]) for e in picked)
                    s["lowest"] = min(s["lowest"], vtree._low(ls, la, d + 1))
                    up = vtree._up(us, ua, d + 1)
                    if up < s["best"]:
                        s["best"] = up
                        s["tgt"] = cover.gap_target(up, 0.0, 0.0)
                        s["design"] = picked
                continue
            child = np.asarray([j for j in opn if not (gm[j] & gm[a]).any()], dtype=np.int64)
            s["work"] += opn.size
            if child.size == 0:
                continue
            node(d + 1, child, kid, pis, sig, flo + clo[a], fab + abs(clo[a]), fup + cup[a], fua + abs(cup[a]),
                 chosen + [a])

    unc0 = vtree._mask_of(np.arange(n), Wd)
    pi0 = np.ascontiguousarray(root.pi, dtype=float)
    stopped = False
    try:
        node(0, np.arange(C, dtype=np.int64), unc0, pi0, float(max(root.sigma, 0.0)), 0.0, 0.0, 0.0, 0.0, [])
    except _Stop:
        stopped = True
    return stopped, s["best"], sorted(int(j) for j in s["design"]), s["nodes"], s["work"]


#: The prune counts' columns by name, as ``vtree.search`` reports them in ``counts`` (``vtree.COUNT_NAMES``): what
#: became of each node, by the first rule that settled it, then the groups each list and bound dealt with.
COUNT_NAMES = ("designs", "short_covers", "table", "budget", "empty", "at_parent", "after_steps", "stranded",
               "branched", "listed", "ruled_out", "open", "fixed")


def count_tree(pool, root, keep, k, best_up, T, fix, table=True, budget=None, node_limit=BIG, rules=None):
    """The volume tree's search depth first in Python, as ``replay_tree`` runs it, with the covered-set table
    (``table``, held in a dict with no capacity limit) and the path budget (``budget``: a pair of one reduced cost a
    pool row and a base, or None), tallying by depth each node under the rule that settled it and the groups each
    rule removed. Returns (stopped, best, sorted design positions, nodes, work, counts), ``counts`` a dict from each
    of ``COUNT_NAMES`` to one count a depth, the root's first.

    A node is counted at its depth, a group placed at depth d making a node at depth d + 1, under the first of these
    that holds, in the order the tree tests them: the group covers the units left (``designs``, or ``short_covers``
    when the design would have fewer than k groups); the covered-set table rules it out (``table``); the path budget
    rules it out (``budget``); no group is left for its list (``empty``); its bound prunes it at the multipliers it
    starts from (``at_parent``) or after volume steps (``after_steps``); a unit left is held by no open group after
    fixing (``stranded``); or it branches (``branched``). The groups: ``listed`` those scanned for a node's list (the
    parent's open groups), ``ruled_out`` those of them the path budget dropped, tested before the unit clash,
    ``open`` those open when a node is bounded and ``fixed`` those its reduced-cost fixing dropped."""
    rules = library_rules() if rules is None else rules
    keep = np.asarray(keep, dtype=np.int64)
    n = int(pool.unit_indices.size)
    mem = np.ascontiguousarray(pool.members[keep], dtype=np.int64)
    clo = np.ascontiguousarray(pool.cost_lo[keep], dtype=float)
    cup = np.ascontiguousarray(pool.cost_up[keep], dtype=float)
    C, W = mem.shape
    Wd = vtree._words(n)
    gm = vtree._group_masks(mem, Wd)
    pib, xt, xbar = np.empty(n), np.empty(C), np.empty(C)
    v, r0, r1, pit, pf = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    rcv, act, rcl = np.empty(C), np.empty(C, dtype=np.int64), np.empty(C)
    counts = {name: np.zeros(n // 2 + 3, dtype=np.int64) for name in COUNT_NAMES}
    rcp, Lr = None, 0.0
    if budget is not None:
        rcp, Lr = np.maximum(np.asarray(budget[0], dtype=float)[keep], 0.0), float(budget[1])
    seen = {}
    s = dict(nodes=0, work=0, best=float(best_up), design=[], lowest=np.inf)
    s["tgt"] = cover.gap_target(s["best"], 0.0, 0.0)

    def has(m, u):
        return bool((int(m[u >> 6]) >> (u & 63)) & 1)

    def node(d, opn, unc, pin, s_in, flo, fab, fup, fua, rs, chosen):
        kk = k - d if k > d else 0
        f_lo = vtree._low(flo, fab, d)
        target = s["tgt"] - f_lo
        no = opn.size
        counts["open"][d] += no
        s_out, steps, priced = dense_volume(mem, clo, opn, 0, no, unc, n, kk, pin, s_in, target, T, pib, xt, xbar,
                                            v, r0, r1, pit, rcv, act, pf, float(vtree.PRICING_KAPPA),
                                            float(rules[0]), float(rules[1]), float(rules[2]), int(rules[3]))
        s["work"] += int(priced)
        L = vtree._bound_at(mem, clo, opn, 0, no, pib, s_out, unc, n, kk, rcl)
        s["work"] += no
        tot = L + f_lo
        tot = tot - (vtree._gam(2) * abs(tot) + vtree._ETA)
        if tot >= s["tgt"]:
            counts["at_parent" if steps == 0 else "after_steps"][d] += 1
            return
        pis, sig = pib.copy(), s_out
        if fix:
            kept = []
            for i in range(no):
                lo = rcl[i]
                if lo > 0.0:
                    tj = L + lo + f_lo
                    tj = tj - (vtree._gam(3) * (abs(L) + lo + abs(f_lo)) + vtree._ETA)
                    if tj >= s["tgt"]:
                        continue
                kept.append(opn[i])
            counts["fixed"][d] += no - len(kept)
            opn = np.asarray(kept, dtype=np.int64)
        cnt = np.zeros(n, dtype=np.int64)
        for j in opn:
            for u in mem[j]:
                if u >= 0:
                    cnt[u] += 1
        g0, cmin = -1, C + 1
        for u in range(n):
            if has(unc, u) and cnt[u] < cmin:
                cmin, g0 = cnt[u], u
        if cmin == 0:
            counts["stranded"][d] += 1
            return
        counts["branched"][d] += 1
        cands = [j for j in opn if has(gm[j], g0)]
        keys = []
        for j in cands:
            rcj = clo[j]
            for u in mem[j]:
                if u >= 0:
                    rcj -= pis[u]
            keys.append(rcj)
        order = np.argsort(np.asarray(keys, dtype=float), kind="mergesort")
        for a in (cands[i] for i in order):
            if s["nodes"] >= node_limit:
                raise _Stop
            s["nodes"] += 1
            kid = unc & ~gm[a]
            if not kid.any():
                if d + 1 >= k:
                    counts["designs"][d + 1] += 1
                    picked = chosen + [a]
                    us = sum(cup[e] for e in picked)
                    ua = sum(abs(cup[e]) for e in picked)
                    ls = sum(clo[e] for e in picked)
                    la = sum(abs(clo[e]) for e in picked)
                    s["lowest"] = min(s["lowest"], vtree._low(ls, la, d + 1))
                    up = vtree._up(us, ua, d + 1)
                    if up < s["best"]:
                        s["best"] = up
                        s["tgt"] = cover.gap_target(up, 0.0, 0.0)
                        s["design"] = picked
                else:
                    counts["short_covers"][d + 1] += 1
                continue
            us, ua = fup + cup[a], fua + abs(cup[a])
            if table:
                key = (kid.tobytes(), d + 1)
                if key in seen:
                    if seen[key] <= vtree._low(flo + clo[a], fab + abs(clo[a]), d + 1):
                        counts["table"][d + 1] += 1
                        continue
                    seen[key] = min(seen[key], vtree._up(us, ua, d + 1))
                else:
                    seen[key] = vtree._up(us, ua, d + 1)
            rnew = 0.0
            if rcp is not None:
                rnew = rs + rcp[a]
                if vtree._budget_low(Lr, rnew, d + 1) >= s["tgt"]:
                    counts["budget"][d + 1] += 1
                    continue
            s["work"] += opn.size
            counts["listed"][d + 1] += opn.size
            fits = [j for j in opn if not (gm[j] & gm[a]).any()]
            if rcp is not None:
                thr = vtree._budget_cut(s["tgt"], Lr, rnew, d + 1)
                counts["ruled_out"][d + 1] += sum(1 for j in opn if not rcp[j] < thr)
                fits = [j for j in fits if rcp[j] < thr]
            if not fits:
                counts["empty"][d + 1] += 1
                continue
            node(d + 1, np.asarray(fits, dtype=np.int64), kid, pis, sig, flo + clo[a], fab + abs(clo[a]), us, ua,
                 rnew, chosen + [a])

    unc0 = vtree._mask_of(np.arange(n), Wd)
    pi0 = np.ascontiguousarray(root.pi, dtype=float)
    stopped = False
    try:
        node(0, np.arange(C, dtype=np.int64), unc0, pi0, float(max(root.sigma, 0.0)), 0.0, 0.0, 0.0, 0.0, 0.0, [])
    except _Stop:
        stopped = True
    return stopped, s["best"], sorted(int(j) for j in s["design"]), s["nodes"], s["work"], counts
