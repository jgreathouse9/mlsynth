"""The exact-cover search's branching counts, kept as the search moves instead of recounted at every node.

:func:`mlsynth.utils.pangeo_helpers.cover._cover` branches on the uncovered unit with the fewest groups that still
fit, the first such unit on a tie (Knuth, "Dancing links", 2000, the choice of column S in Algorithm X). It used to
count each unit's fitting groups at every node, reading every uncovered unit's list of groups and every member of
each. It now keeps the counts (Knuth's column sizes) and a mark on every group that no longer fits: placing a group
marks the open groups that meet it and takes one from the count of each of their units, and leaving it puts them
back, in reverse order, as dancing links restores its lists. A node then reads the lists of its own group's units
only.

Both forms make the same decisions, so the search is the same: the same nodes in the same order, the same design,
bounds and counts. The oracle is the recounting kernel itself, kept here as :func:`_recount_py` (the code of
``cover._cover`` before the change, compiled here), run on the arguments the search passes to the kernel and
compared with it exactly, over the arguments every caller passes: the start design's window, a node cap, an
incumbent, a gap, a fixed group, clique duals with shifted costs, and arms past 64 units.
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from numba import njit

from mlsynth.utils.pangeo_helpers import columns, cover
from mlsynth.utils.pangeo_helpers.cover import (P_DEPTH, P_INCUMBENT, P_NODES, P_ROOT_DONE, P_ROOT_TOTAL,
                                                P_TOTAL, PROGRESS_EVERY, _ETA, gap_target)


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _setup(seed, n, Q, min_pairs=1, T=12):
    Y = _panel(seed, n, T)
    idx = np.arange(n)
    pool = columns.score_columns(idx, Y, Q)
    k = columns.min_groups(n, Q, min_pairs)
    root = columns.root_lp(pool, k)
    return pool, k, root


# --- the oracle: the recounting kernel, as cover._cover was before the counts were kept ----------------------------

@njit(cache=False)
def _fits(rows, col, Ucur):
    for t in range(rows.shape[1]):
        p = rows[col, t]
        if p < 0:
            break
        if (Ucur[p >> 6] >> np.uint64(p & 63)) & np.uint64(1) == np.uint64(0):
            return False
    return True


@njit(cache=False)
def _threshold(best_up, muS):
    if muS == 0.0:
        return best_up
    t = best_up + muS
    return t + 2.0 * 2.0 ** -53 * abs(t)


@njit(cache=False)
def _report(prog, nodes, base, best_up, depth, root_done, root_total):
    prog[P_NODES] = nodes
    prog[P_TOTAL] = base + nodes
    prog[P_INCUMBENT] = best_up
    prog[P_DEPTH] = depth
    prog[P_ROOT_DONE] = root_done
    prog[P_ROOT_TOTAL] = root_total


@njit(cache=False)
def _recount(n, W, rows, size, lo, up, tlo, pisum, gptr, gcols, S0, absA0, sm, k, Q, best_up, g2,
             node_limit, unc, P0, R0, T0, kptr, kmem, mu, gkptr, gk, muS, gK, shifted,
             prog, rel, ab):
    maxd = n // 2 + 1
    base = prog[P_TOTAL]
    Ud = np.zeros((maxd + 1, W), np.uint64)
    Pd = np.zeros(maxd + 1)
    Rd = np.zeros(maxd + 1)
    nK = kptr.size - 1
    hit = np.zeros(max(nK, 1), np.int64)
    last = np.full(maxd + 1, -1, np.int64)
    Sd = np.zeros(maxd + 1)
    Nd = np.zeros(maxd + 1, np.int64)
    Gd = np.zeros(maxd + 1, np.int64)
    Kd = np.zeros(maxd + 1, np.int64)
    path = np.zeros(maxd + 1, np.int64)
    best_path = np.full(maxd + 1, -1, np.int64)
    n0 = 0
    for i in range(n):
        if unc[i]:
            Ud[0, i >> 6] |= np.uint64(1) << np.uint64(i & 63)
            n0 += 1
    Sd[0] = S0
    Nd[0] = n0
    Pd[0] = P0
    Rd[0] = R0
    thr = _threshold(gap_target(best_up, rel, ab), muS)
    lowest = np.inf
    nodes = 0
    status = 0
    bc = 1 << 60
    g0 = -1
    for i in range(n):
        if not unc[i]:
            continue
        c = gptr[i + 1] - gptr[i]
        if c < bc:
            bc = c
            g0 = i
    if bc == 0:
        return 0, 0, best_up, lowest, best_path
    Gd[0] = g0
    Kd[0] = gptr[g0]
    root_total = gptr[g0 + 1] - gptr[g0]
    depth = 0
    while depth >= 0:
        if nK > 0 and last[depth] >= 0:
            c0 = last[depth]
            for q in range(gkptr[c0], gkptr[c0 + 1]):
                hit[gk[q]] -= 1
            last[depth] = -1
        g = Gd[depth]
        if Kd[depth] >= gptr[g + 1]:
            depth -= 1
            continue
        col = gcols[Kd[depth]]
        Kd[depth] += 1
        if not _fits(rows, col, Ud[depth]):
            continue
        nodes += 1
        if nodes > node_limit:
            status = 1
            break
        if nodes % PROGRESS_EVERY == 0:
            _report(prog, nodes, base, best_up, depth, Kd[0] - gptr[g0], root_total)
        if nK > 0:
            for q in range(gkptr[col], gkptr[col + 1]):
                hit[gk[q]] += 1
            last[depth] = col
        c1 = depth + 1
        P1 = Pd[depth] + lo[col]
        R1 = Rd[depth] + up[col]
        S1 = Sd[depth] - pisum[col]
        u1 = Nd[depth] - size[col]
        path[depth] = col
        if u1 == 0:
            if c1 < k:
                continue
            if shifted:
                T1 = T0
                for t in range(c1):
                    T1 += tlo[path[t]]
            else:
                T1 = P1
            leaf = T1 - g2 * (T1 + absA0)
            if leaf < lowest:
                lowest = leaf
            r_up = R1 + g2 * R1
            if r_up < best_up:
                best_up = r_up
                thr = _threshold(gap_target(best_up, rel, ab), muS)
                for t in range(c1):
                    best_path[t] = path[t]
                for t in range(c1, maxd + 1):
                    best_path[t] = -1
            continue
        r_lo = (u1 + 2 * Q - 1) // (2 * Q)
        if k - c1 > r_lo:
            r_lo = k - c1
        r_hi = u1 // 2
        if r_lo > r_hi:
            continue
        rt = r_lo * sm if r_lo * sm < r_hi * sm else r_hi * sm
        lb = P1 + S1 + rt
        margin = g2 * (P1 + absA0 + r_hi * abs(sm)) + _ETA
        if lb - margin >= thr:
            continue
        for w in range(W):
            Ud[depth + 1, w] = Ud[depth, w]
        for t in range(rows.shape[1]):
            p = rows[col, t]
            if p < 0:
                break
            Ud[depth + 1, p >> 6] &= ~(np.uint64(1) << np.uint64(p & 63))
        if nK > 0:
            cr = 0.0
            for K in range(nK):
                if hit[K] > 0 or mu[K] <= 0.0:
                    continue
                alive = False
                for q in range(kptr[K], kptr[K + 1]):
                    if _fits(rows, kmem[q], Ud[depth + 1]):
                        alive = True
                        break
                if not alive:
                    cr += mu[K]
            if cr > 0.0 and lb + cr - margin - gK * (abs(lb) + cr) >= thr:
                continue
        bc = 1 << 60
        gb = -1
        for w in range(W):
            x = Ud[depth + 1, w]
            while x != np.uint64(0):
                b = 0
                y = x
                while (y & np.uint64(1)) == np.uint64(0):
                    y >>= np.uint64(1)
                    b += 1
                x &= x - np.uint64(1)
                i = w * 64 + b
                c = 0
                for q in range(gptr[i], gptr[i + 1]):
                    if _fits(rows, gcols[q], Ud[depth + 1]):
                        c += 1
                        if c >= bc:
                            break
                if c < bc:
                    bc = c
                    gb = i
                    if c == 0:
                        break
            if bc == 0:
                break
        if bc == 0:
            continue
        depth += 1
        Pd[depth] = P1
        Rd[depth] = R1
        Sd[depth] = S1
        Nd[depth] = u1
        Gd[depth] = gb
        Kd[depth] = gptr[gb]
    return status, nodes, best_up, lowest, best_path


def _kernel_calls(monkeypatch, run):
    """The arguments of every call ``run`` makes to the kernel, with the kernel's results."""
    calls = []
    real = cover._cover

    def spy(*args):
        out = real(*args)
        calls.append((args, out))
        return out

    monkeypatch.setattr(cover, "_cover", spy)
    run()
    monkeypatch.setattr(cover, "_cover", real)
    return calls


def _same(a, b):
    """Two kernel results equal exactly: status, nodes, incumbent bound, lowest leaf bound and the design's path."""
    sa, na, ua, la, pa = a
    sb, nb, ub, lb, pb = b
    return (int(sa) == int(sb) and int(na) == int(nb) and float(ua) == float(ub) and float(la) == float(lb)
            and np.array_equal(pa, pb))


def _check_calls(calls):
    assert calls
    for args, out in calls:
        args = list(args)
        args[-3] = cover.new_progress()                   # the progress array is the only argument written
        ref = _recount(*args)
        assert _same(out, ref), (out, ref)


# --- unit: the bookkeeping ------------------------------------------------------------------------------------------

def _lists(rows, n):
    """Each unit's groups, as the search builds them: gptr / gcols."""
    unit = rows.ravel()
    col = np.repeat(np.arange(rows.shape[0]), rows.shape[1])
    ok = unit >= 0
    unit, col = unit[ok], col[ok]
    order = np.lexsort((col, unit))
    gcols = col[order].astype(np.int64)
    gptr = np.zeros(n + 1, dtype=np.int64)
    gptr[1:] = np.cumsum(np.bincount(unit, minlength=n))
    return gptr, gcols


def _open_counts(rows, n, gone):
    """Each unit's count of the groups not marked gone, counted from scratch."""
    cnt = np.zeros(n, dtype=np.int64)
    for j in range(rows.shape[0]):
        if not gone[j]:
            for p in rows[j][rows[j] >= 0]:
                cnt[p] += 1
    return cnt


def test_taking_a_group_closes_every_open_group_that_meets_it_and_counts_them_out():
    """Unit: placing a group marks every open group that shares a unit with it (itself included) and no other,
    pushes them on the stack, and leaves each unit's count equal to its open groups counted from scratch."""
    rows = np.array([[0, 1, -1], [1, 2, -1], [2, 3, -1], [0, 3, -1], [4, 5, -1], [0, 4, 5]], dtype=np.int64)
    n = 6
    gptr, gcols = _lists(rows, n)
    gone = np.zeros(6, dtype=np.bool_)
    cnt = _open_counts(rows, n, gone)
    stack = np.empty(6, dtype=np.int64)
    top = cover._take(rows, 0, gptr, gcols, gone, cnt, stack, 0)
    assert sorted(stack[:top].tolist()) == [0, 1, 3, 5]
    assert gone.tolist() == [True, True, False, True, False, True]
    assert cnt.tolist() == _open_counts(rows, n, gone).tolist()


def test_a_group_already_closed_is_not_counted_out_twice():
    """Edge: a group closed by an earlier placement is skipped, so its units' counts drop once."""
    rows = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
    n = 4
    gptr, gcols = _lists(rows, n)
    gone = np.zeros(3, dtype=np.bool_)
    cnt = _open_counts(rows, n, gone)
    stack = np.empty(3, dtype=np.int64)
    top = cover._take(rows, 0, gptr, gcols, gone, cnt, stack, 0)       # closes 0 and 1
    top = cover._take(rows, 2, gptr, gcols, gone, cnt, stack, top)     # 1 is closed already: closes 2 only
    assert top == 3 and gone.all()
    assert cnt.tolist() == [0, 0, 0, 0]


def test_restoring_puts_back_exactly_what_was_taken():
    """Unit: restoring down to a mark reopens the groups pushed after it, in reverse, and the counts with them."""
    rows = np.array([[0, 1, -1], [1, 2, -1], [2, 3, -1], [0, 3, -1], [4, 5, -1], [0, 4, 5]], dtype=np.int64)
    n = 6
    gptr, gcols = _lists(rows, n)
    gone = np.zeros(6, dtype=np.bool_)
    cnt = _open_counts(rows, n, gone)
    stack = np.empty(6, dtype=np.int64)
    top = cover._take(rows, 4, gptr, gcols, gone, cnt, stack, 0)       # closes 4 and 5
    mark_gone, mark_cnt = gone.copy(), cnt.copy()
    top2 = cover._take(rows, 1, gptr, gcols, gone, cnt, stack, top)    # closes 0, 1 and 2
    assert top2 > top
    assert cover._restore(rows, gone, cnt, stack, top2, top) == top
    assert gone.tolist() == mark_gone.tolist() and cnt.tolist() == mark_cnt.tolist()
    assert cover._restore(rows, gone, cnt, stack, top, 0) == 0
    assert not gone.any() and cnt.tolist() == _open_counts(rows, n, gone).tolist()


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10**6), n=st.integers(2, 9), width=st.integers(2, 4), groups=st.integers(1, 14),
       picks=st.integers(1, 6))
def test_property_take_and_restore_keep_the_counts_of_the_open_groups(seed, n, width, groups, picks):
    """Property: over any family of groups and any sequence of placements of open groups, the counts after each
    placement are the open groups counted from scratch, a closed group meets some placed group, an open one meets
    none, and restoring step by step returns every earlier state exactly."""
    rng = np.random.default_rng(seed)
    rows = -np.ones((groups, width), dtype=np.int64)
    for j in range(groups):
        size = int(rng.integers(1, min(width, n) + 1))
        rows[j, :size] = np.sort(rng.choice(n, size=size, replace=False))
    gptr, gcols = _lists(rows, n)
    gone = np.zeros(groups, dtype=np.bool_)
    cnt = _open_counts(rows, n, gone)
    stack = np.empty(groups, dtype=np.int64)
    top, marks, states, placed = 0, [], [], []
    for _ in range(picks):
        open_ = np.flatnonzero(~gone)
        if open_.size == 0:
            break
        col = int(rng.choice(open_))
        marks.append(top)
        states.append((gone.copy(), cnt.copy()))
        top = cover._take(rows, col, gptr, gcols, gone, cnt, stack, top)
        placed.append(set(rows[col][rows[col] >= 0].tolist()))
        assert cnt.tolist() == _open_counts(rows, n, gone).tolist()
        covered = set().union(*placed)
        for j in range(groups):
            assert gone[j] == bool(set(rows[j][rows[j] >= 0].tolist()) & covered)
    for mark, (g0, c0) in zip(reversed(marks), reversed(states)):
        top = cover._restore(rows, gone, cnt, stack, top, mark)
        assert top == mark and gone.tolist() == g0.tolist() and cnt.tolist() == c0.tolist()


# --- the search against the recounting oracle ----------------------------------------------------------------------

def test_smoke_the_start_design_is_the_recounting_search(monkeypatch):
    pool, k, root = _setup(3, 14, 2)
    calls = _kernel_calls(monkeypatch, lambda: cover.start_design(pool, root, k, 2))
    _check_calls(calls)


def test_a_full_search_is_the_recounting_search_node_for_node(monkeypatch):
    pool, k, root = _setup(5, 12, 2)
    calls = _kernel_calls(monkeypatch, lambda: cover.search(pool, root, np.arange(len(pool)), k, 2, np.inf, 10**7))
    _check_calls(calls)
    (args, out), = calls
    assert out[0] == 0 and out[1] > 100                                 # proved, over many nodes


def test_a_capped_search_stops_at_the_same_node(monkeypatch):
    pool, k, root = _setup(6, 14, 2)
    for cap in (1, 7, 300):
        calls = _kernel_calls(monkeypatch,
                              lambda: cover.search(pool, root, np.arange(len(pool)), k, 2, np.inf, cap))
        _check_calls(calls)
        assert calls[0][1][0] == 1 and calls[0][1][1] == cap + 1


def test_clique_duals_and_shifted_costs_give_the_recounting_search(monkeypatch):
    """The duals of the LP with clique cuts, its shifted costs, and the clique credit at every node, which reads
    which of a clique's groups still fit."""
    pool, k, root = _setup(7, 16, 2, T=20)
    keep = np.arange(len(pool))
    cliques = columns._separate_cliques(pool, keep, k)
    duals, _, _ = columns._residual_lp(pool, keep, np.arange(16), k, cliques)
    assert len(cliques) > 0 and duals.cost_lo is not None
    calls = _kernel_calls(monkeypatch, lambda: cover.search(pool, duals, keep, k, 2, np.inf, 10**7))
    _check_calls(calls)


def test_a_fixed_group_gives_the_recounting_search(monkeypatch):
    """The re-optimised search's call: a fixed group, the rows disjoint from it, and the residual LP's duals."""
    pool, k, root = _setup(7, 14, 2, T=20)
    j = int(np.argmin(root.reduced_costs))
    fixed = set(int(p) for p in pool.members[j][pool.members[j] >= 0])
    left = np.array([r for r in range(len(pool)) if not (set(int(p) for p in pool.members[r][pool.members[r] >= 0])
                                                          & fixed)], dtype=np.int64)
    units = np.array([u for u in range(14) if u not in fixed], dtype=np.int64)
    duals, _, _ = columns._residual_lp(pool, left, units, max(k - 1, 1))
    calls = _kernel_calls(monkeypatch, lambda: cover.search(pool, duals, left, k, 2, np.inf, 10**7, fixed=(j,)))
    _check_calls(calls)


def test_kept_groups_over_a_fixed_unit_never_fit(monkeypatch):
    """Edge: the callers keep only groups disjoint from the fixed ones; handed every group, the kernel counts the
    ones over a fixed unit as closed from the start, as the recounting kernel found them not to fit."""
    pool, k, root = _setup(8, 10, 2)
    j = int(np.argmin(root.reduced_costs))
    calls = _kernel_calls(monkeypatch, lambda: cover.search(pool, root, np.arange(len(pool)), k, 2, np.inf, 10**6,
                                                            fixed=(j,)))
    _check_calls(calls)
    (args, out), = calls
    assert out[0] == 0 and out[1] > 0


def test_past_64_units_the_counts_read_every_mask_word(monkeypatch):
    """Edge: at 66 units the uncovered set spans two words, and the branching reads the second."""
    rng = np.random.default_rng(16)
    base = rng.normal(size=(33, 8)).cumsum(axis=1) * 10.0
    Y = np.repeat(base, 2, axis=0) + rng.normal(scale=1e-3, size=(66, 8))
    pool = columns.score_columns(np.arange(66), Y, 1)
    k = columns.min_groups(66, 1, 1)
    root = columns.root_lp(pool, k)
    keep = np.flatnonzero(root.reduced_costs <= np.partition(root.reduced_costs, 400)[400])
    calls = _kernel_calls(monkeypatch, lambda: cover.search(pool, root, keep, k, 1, np.inf, 20000))
    _check_calls(calls)


def test_groups_that_miss_a_unit_end_the_search_at_the_root(monkeypatch):
    """Edge: no kept group holds unit 0; both kernels end at once with no node."""
    pool, k, root = _setup(14, 8, 2)
    keep = np.flatnonzero(~(pool.members == 0).any(axis=1))
    calls = _kernel_calls(monkeypatch, lambda: cover.search(pool, root, keep, k, 2, np.inf, 10**7))
    _check_calls(calls)
    assert calls[0][1][1] == 0


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(seed=st.integers(0, 10**6), Q=st.sampled_from([1, 2, 3]), n=st.integers(3, 14),
       window=st.sampled_from(["all", "small", "random"]), cap=st.sampled_from([1, 5, 50, 2000, 10**7]),
       incumbent=st.sampled_from(["none", "above", "below"]), rel=st.sampled_from([0.0, 0.01, 0.2]),
       duals=st.sampled_from(["root", "cliques", "shift"]), fix=st.booleans())
def test_property_the_search_is_the_recounting_search(monkeypatch, seed, Q, n, window, cap, incumbent, rel, duals,
                                                      fix):
    """Property: over arms, windows, caps, incumbents, gaps, fixed groups and duals, the kernel returns exactly what
    the recounting kernel returns on the same arguments."""
    if Q == 3:
        n = min(n, 10)
    if Q == 1 and n % 2:
        n += 1
    pool, k, root = _setup(seed, n, Q, T=14)
    rng = np.random.default_rng(seed)
    rows = np.arange(len(pool))
    fixed = ()
    units = np.arange(n)
    if fix and k >= 2:
        j = int(rng.integers(len(pool)))
        mem = set(int(p) for p in pool.members[j][pool.members[j] >= 0])
        if n - len(mem) >= 2:
            fixed = (j,)
            rows = np.array([r for r in rows if not (set(int(p) for p in pool.members[r][pool.members[r] >= 0])
                                                       & mem)], dtype=np.int64)
            units = np.array([u for u in range(n) if u not in mem], dtype=np.int64)
    if window == "small" and rows.size > 4:
        rc = np.asarray(root.reduced_costs)[rows]
        rows = rows[rc <= np.partition(rc, min(rows.size - 1, 4 * n))[min(rows.size - 1, 4 * n)]]
    elif window == "random" and rows.size > 4:
        rows = np.sort(rng.choice(rows, size=max(rows.size // 2, 1), replace=False))
    kk = max(k - len(fixed), 1)
    use = root
    if duals == "cliques":
        cl = columns._separate_cliques(pool, rows, kk)
        out = columns._residual_lp(pool, rows, units, kk, cl)
        use = out[0] if out is not None else root
    elif duals == "shift":
        use = columns._Duals(np.asarray(root.pi, dtype=float), float(root.sigma), np.asarray(root.reduced_costs),
                             cost_lo=np.array(pool.cost_lo, copy=True))
    best = np.inf
    if incumbent != "none":
        full = cover.search(pool, root, np.arange(len(pool)), k, Q, np.inf, 10**6)
        if full.rows.size:
            best = full.upper * (1.05 if incumbent == "above" else 0.999)
    calls = _kernel_calls(monkeypatch, lambda: cover.search(pool, use, rows, k, Q, best, cap, fixed=fixed,
                                                            rel_gap=rel))
    _check_calls(calls)
