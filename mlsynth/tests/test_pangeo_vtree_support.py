"""The volume step of the volume tree (:mod:`mlsynth.utils.pangeo_helpers.vtree`) on the averaged primal's support.

Each step forms the residual of the averaged primal ``xbar`` and then updates ``xbar`` toward the Lagrangian
minimiser ``xt``. Both read only the positions where ``xbar`` or ``xt`` is nonzero, and on the Trimmed Match example
data (174 geos, Q = 2) that support is 0.05% of the open groups at the depth where the proof works. The step keeps
the support as a sorted list and passes over it alone; outside it both vectors are exactly zero, so each pass forms
the same terms in the same order as a pass over every open group. The tests hold the step to that claim against the
pass over every open group (``_dense_volume`` below, the step before the change, compiled the same way): every
iterate equal bit for bit, on benign arms, on ill-conditioned inputs and over a property's domain; and the marks
the step uses to build the list are clear when it returns, since the tree hands the same arrays to every node.
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.utils.pangeo_helpers import columns, vtree
from mlsynth.utils.pangeo_helpers.vtree import (_has, _may_skip, _price, _price_act, _price_full, _resid, njit)


@njit
def _dense_volume(mem, clo, opn, o0, no, uncm, n, kk, pi0, s0, target, T,
                  pib, xt, xbar, v, r0, r1, pit, rcv, act, pf, kappa):
    """The volume step with both of its passes over every open group (vtree._volume before the support list)."""
    W = mem.shape[1]
    for u in range(n):
        pib[u] = pi0[u] if _has(uncm, u) else 0.0
    sb = s0 if kk > 0 else 0.0
    zb = _price(mem, clo, opn, o0, no, pib, sb, uncm, n, kk, xt)
    priced = no
    fixed_target = np.isfinite(target)
    if fixed_target and zb >= target:
        return sb, 0, priced
    tg = target if fixed_target else zb + 0.05 * abs(zb) + 1e-12
    for i in range(no):
        xbar[i] = xt[i]
    lam, uu, reds = 0.1, 0.1, 0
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
        vs = _resid(mem, opn, o0, no, xbar, uncm, n, kk, v)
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
            zt, vt = _price_act(mem, clo, opn, o0, na, pit, sgt, uncm, n, kk, xt, r1, act)
            priced += na
        else:
            delta = kappa * move
            zt, vt, na, cmax, pfmax = _price_full(mem, clo, opn, o0, no, pit, sgt, uncm, n, kk, xt, r1, rcv, act,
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
                lam = min(lam * 1.1, 2.0)
            for u in range(n):
                pib[u] = pit[u]
            sb, zb, reds = sgt, zt, 0
            if not fixed_target and zb > 0.95 * tg:
                tg = zb + 0.05 * abs(zb) + 1e-12
        else:
            reds += 1
            if reds >= 20 and lam >= 0.0005:
                lam *= 0.66
                reds = 0
        if t % 100 == 0:
            if zb < z_check + 0.01 * abs(z_check):
                uu = max(uu / 2.0, 1e-5)
            z_check = zb
        if fixed_target and zb >= target:
            break
    return sb, steps, priced


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _arm(seed, n, Q, min_pairs=1):
    pool = columns.score_columns(np.arange(n), _panel(seed, n), Q)
    k = columns.min_groups(n, Q, min_pairs)
    return pool, columns.root_lp(pool, k), k


def _node(pool, root, k, rows=None):
    rows = np.arange(len(pool)) if rows is None else np.asarray(rows, dtype=np.int64)
    n = int(pool.unit_indices.size)
    mem = np.ascontiguousarray(pool.members[rows], dtype=np.int64)
    clo = np.ascontiguousarray(pool.cost_lo[rows], dtype=float)
    return mem, clo, n, k, np.asarray(root.pi, dtype=float).copy(), float(max(root.sigma, 0.0))


def _work(n, C):
    return dict(pib=np.zeros(n), xt=np.zeros(C), xbar=np.zeros(C), v=np.zeros(n), r0=np.zeros(n),
                r1=np.zeros(n), pit=np.zeros(n), rcv=np.zeros(C), act=np.zeros(C, dtype=np.int64), pf=np.zeros(n))


def _args(out):
    return (out["pib"], out["xt"], out["xbar"], out["v"], out["r0"], out["r1"], out["pit"], out["rcv"], out["act"],
            out["pf"])


def _both(mem, clo, n, kk, pi0, s0, target, T, kappa=vtree.PRICING_KAPPA, units=None, opn=None, o0=0, no=None,
          marks=None):
    """The library's step and the dense one on the same input; returns both outputs (work arrays included)."""
    C = mem.shape[0]
    opn = np.arange(C, dtype=np.int64) if opn is None else opn
    no = C if no is None else no
    uncm = vtree._mask_of(np.arange(n) if units is None else units, vtree._words(n))
    lib, ref = _work(n, C), _work(n, C)
    sup = np.zeros(C, dtype=np.int64)
    ins = np.zeros(C, dtype=np.int8) if marks is None else marks
    newp = np.zeros(C, dtype=np.int64)
    s, steps, priced = vtree._volume(mem, clo, opn, o0, no, uncm, n, kk, pi0, s0, float(target), int(T),
                                     *_args(lib), float(kappa), sup, ins, newp)
    lib.update(sigma=s, steps=steps, priced=priced, ins=ins)
    s, steps, priced = _dense_volume(mem, clo, opn, o0, no, uncm, n, kk, pi0, s0, float(target), int(T),
                                     *_args(ref), float(kappa))
    ref.update(sigma=s, steps=steps, priced=priced)
    return lib, ref


def _same(lib, ref, no):
    for key in ("pib", "pf", "v", "r1", "pit"):
        assert np.array_equal(lib[key], ref[key]), f"the support-list step changed {key}"
    for key in ("xt", "xbar"):
        assert np.array_equal(lib[key][:no], ref[key][:no]), f"the support-list step changed {key}"
    assert (lib["sigma"], lib["steps"], lib["priced"]) == (ref["sigma"], ref["steps"], ref["priced"])
    assert not lib["ins"].any(), "the support marks are clear when the step returns"


def _ill_conditioned(rng, n, C, level, spread, W):
    mem = -np.ones((C, W), dtype=np.int64)
    for j in range(C):
        m = int(rng.integers(1, W + 1))
        mem[j, :m] = rng.choice(n, size=m, replace=False)
    size = (mem >= 0).sum(axis=1)
    pi = level / W * (1.0 + spread * rng.normal(size=n))
    clo = np.array([pi[mem[j, :size[j]]].sum() for j in range(C)]) + level * spread * rng.normal(size=C)
    return mem, clo, pi


# ----------------------------------------------------------------------------- smoke


def test_smoke_the_support_list_step_runs():
    pool, root, k = _arm(3, 12, 2)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    lib, ref = _both(mem, clo, n, kk, pi0, s0, np.inf, 50)
    assert np.isfinite(lib["pib"]).all() and lib["sigma"] >= 0.0 and 0 < lib["steps"] <= 50
    _same(lib, ref, mem.shape[0])


# ----------------------------------------------------------------------------- the iterates are unchanged


@pytest.mark.parametrize("seed,n,Q,min_pairs", [(1, 12, 2, 1), (2, 10, 3, 1), (5, 14, 2, 1), (7, 9, 4, 1),
                                               (4, 12, 2, 4)])
@pytest.mark.parametrize("kappa", [0.0, vtree.PRICING_KAPPA])
@pytest.mark.parametrize("finite_target", [True, False])
def test_the_support_list_step_is_the_dense_step(seed, n, Q, min_pairs, kappa, finite_target):
    pool, root, k = _arm(seed, n, Q, min_pairs)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    target = float(root.bound) * 1.2 if finite_target else np.inf
    lib, ref = _both(mem, clo, n, kk, pi0, s0, target, 200, kappa)
    _same(lib, ref, mem.shape[0])


def test_the_support_grows_during_the_step():
    # The minimiser takes groups the first pricing did not, so the list is extended: a step that kept only the
    # first support would differ from the dense one here.
    pool, root, k = _arm(5, 14, 3)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    C = mem.shape[0]
    uncm = vtree._mask_of(np.arange(n), vtree._words(n))
    xt0 = np.zeros(C)
    _price(mem, clo, np.arange(C, dtype=np.int64), 0, C, pi0, s0, uncm, n, kk, xt0)
    lib, ref = _both(mem, clo, n, kk, pi0, s0, np.inf, 200)
    assert np.flatnonzero(ref["xbar"]).size > np.flatnonzero(xt0).size, "the support grows on this arm"
    _same(lib, ref, C)


def test_the_support_list_step_on_a_node():
    pool, root, k = _arm(6, 14, 3)
    first = int(np.argmin(pool.cost))
    taken = set(int(u) for u in pool.members[first] if u >= 0)
    rows = [j for j in range(len(pool)) if not taken & set(int(u) for u in pool.members[j] if u >= 0)]
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k, rows)
    units = np.array(sorted(set(range(n)) - taken))
    lib, ref = _both(mem, clo, n, kk - 1, pi0, s0, np.inf, 150, units=units)
    _same(lib, ref, mem.shape[0])


def test_the_support_list_step_over_an_offset_slice_of_the_open_list():
    # The tree hands each depth a slice opn[o0:o0+no] of one buffer; positions index the slice.
    pool, root, k = _arm(2, 12, 2)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    C = mem.shape[0]
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(C, size=C // 2, replace=False)).astype(np.int64)
    opn = np.concatenate([rng.integers(0, C, size=7), sub]).astype(np.int64)
    lib, ref = _both(mem, clo, n, kk, pi0, s0, np.inf, 120, opn=opn, o0=7, no=sub.size)
    _same(lib, ref, sub.size)


@pytest.mark.parametrize("level,spread", [(1.0, 1e-3), (1e8, 1e-6), (1e12, 1e-3), (1e15, 1e-1)])
def test_the_support_list_step_on_ill_conditioned_inputs(level, spread):
    rng = np.random.default_rng(int(np.log10(level)) + 11)
    n, C, W = 14, 300, 6
    mem, clo, pi = _ill_conditioned(rng, n, C, level, spread, W)
    for kk, s0 in ((0, 0.0), (3, level * spread)):
        lib, ref = _both(mem, clo, n, kk, pi, s0, np.inf, 150)
        _same(lib, ref, C)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 14), Q=st.integers(1, 3), min_pairs=st.integers(1, 3),
       T=st.integers(0, 150), kappa=st.floats(0.0, 64.0), scale=st.sampled_from([1.0, 1.2, np.inf]),
       drop=st.integers(0, 3))
def test_property_the_support_list_step_is_the_dense_step(seed, n, Q, min_pairs, T, kappa, scale, drop):
    if not columns.feasible(n, Q, min_pairs):
        return
    pool, root, k = _arm(seed, n, Q, min_pairs)
    rng = np.random.default_rng(seed)
    rows = np.flatnonzero(rng.uniform(size=len(pool)) >= 0.25 * drop / 3)
    if rows.size == 0:
        return
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k, rows)
    pi0 = pi0 * (1.0 + 0.1 * rng.normal(size=n))
    lib, ref = _both(mem, clo, n, kk, pi0, s0, float(root.bound) * scale, T, kappa)
    _same(lib, ref, mem.shape[0])


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), level=st.sampled_from([1.0, 1e6, 1e12, 1e15]),
       spread=st.sampled_from([1e-9, 1e-6, 1e-3, 1.0]), W=st.integers(1, 6), kk=st.integers(0, 4))
def test_property_the_support_list_step_on_ill_conditioned_inputs(seed, level, spread, W, kk):
    rng = np.random.default_rng(seed)
    n, C = 12, 120
    mem, clo, pi = _ill_conditioned(rng, n, C, level, spread, W)
    lib, ref = _both(mem, clo, n, kk, pi, level * spread * abs(rng.normal()), np.inf, 80)
    _same(lib, ref, C)


# ----------------------------------------------------------------------------- calls in sequence


def test_calls_in_sequence_on_the_same_work_arrays_are_the_dense_steps():
    # The tree reuses one set of marks for every node: marks left set by one call would keep the next call's new
    # positions out of its support.
    marks = np.zeros(0, dtype=np.int8)
    for seed, (n, Q) in enumerate([(12, 2), (12, 2), (10, 3), (12, 2)]):
        pool, root, k = _arm(seed + 20, n, Q)
        mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
        if marks.size < mem.shape[0]:
            marks = np.zeros(mem.shape[0], dtype=np.int8)
        lib, ref = _both(mem, clo, n, kk, pi0, s0, np.inf, 100, marks=marks[:mem.shape[0]])
        _same(lib, ref, mem.shape[0])


@pytest.mark.parametrize("seed,n,Q,min_pairs", [(2, 12, 2, 1), (3, 11, 3, 1), (8, 14, 2, 3), (9, 30, 1, 1)])
def test_the_tree_proves_the_same_design_at_every_kappa(seed, n, Q, min_pairs):
    pool, root, k = _arm(seed, n, Q, min_pairs)
    a = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8, kappa=0.0)
    b = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8)
    assert (a.status, a.nodes, a.upper, a.lower) == (b.status, b.nodes, b.upper, b.lower)
    assert np.array_equal(a.rows, b.rows)


# ----------------------------------------------------------------------------- edges


def test_no_steps_leaves_the_marks_clear():
    pool, root, k = _arm(3, 10, 2)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    lib, ref = _both(mem, clo, n, kk, pi0, s0, np.inf, 0)
    assert lib["steps"] == 0
    _same(lib, ref, mem.shape[0])


def test_a_target_already_met_leaves_the_marks_clear():
    pool, root, k = _arm(3, 10, 2)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    lib, ref = _both(mem, clo, n, kk, pi0, s0, float(root.bound) - 1.0, 50)
    assert lib["steps"] == 0
    _same(lib, ref, mem.shape[0])


def test_a_single_group_and_no_cardinality_row():
    mem = np.array([[0, 1, -1, -1]], dtype=np.int64)
    lib, ref = _both(mem, np.array([1.0]), 2, 0, np.array([0.2, 0.3]), 0.0, np.inf, 60)
    _same(lib, ref, 1)


def test_an_empty_minimiser_and_a_zero_step():
    # Costs far above the multipliers: no group is ever negative, the support stays empty and the step stops when
    # the residual vanishes.
    mem = np.array([[0, -1], [1, -1], [0, 1]], dtype=np.int64)
    lib, ref = _both(mem, np.array([10.0, 10.0, 10.0]), 2, 0, np.zeros(2), 0.0, np.inf, 30)
    assert not lib["xbar"].any()
    _same(lib, ref, 3)


def test_no_open_groups():
    mem = np.zeros((0, 4), dtype=np.int64)
    lib, ref = _both(mem, np.zeros(0), 3, 1, np.array([1.0, 1.0, 1.0]), 0.0, np.inf, 20)
    _same(lib, ref, 0)
