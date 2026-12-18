"""The volume step of the volume tree (:mod:`mlsynth.utils.pangeo_helpers.vtree`) with its passes fused.

Outside pricing, a step's time went to passes over every unit and over the members with their padding: the residual
of the average, the trial point, the step's move, the step length's two sums and the multipliers' update each
passed over all n units and tested each unit's bit in the mask of the units left, and every pass over a group's
members tested each entry for the padding (-1). The step now makes the same iterates with less of that. The members
are padded with a dummy unit n whose multiplier is held at zero, so a reduced cost subtracts zero where it skipped
the padding, and a residual's update writes the dummy's entry, which nothing reads. The unit loops run over the units
left, listed in increasing order once a node. The residual of the updated average is formed while the average is
updated, over the same support in the same order, into a second array that the next step reads. The step length's two
sums and the inner product that decides a green step are formed in one pass. Pricing lists the groups its minimiser
takes for the first time, for the support to merge, and the active list carries each group's row beside its
position.

Each change forms the same terms in the same order, or adds terms that are exactly zero. Subtracting +0 leaves every
number as it is, -0 included; adding +0 does too, except that -0 + 0 is +0, which only the green step's inner
product can meet, and it is only compared with zero, where -0 and +0 agree. So the step's iterates are those of the
step with every pass written out, bit for bit. The tests hold it to that claim against the step written plainly
(``_vtree_reference.dense_volume``, the step before the change, compiled the same way, with the step-size rules as
arguments): every iterate equal on benign arms, on ill-conditioned inputs, under other step-size rules and over
properties' domains, with work arrays that hold garbage on entry; the support's marks clear on return; and the dummy
unit's entries zero. The step is run in the general layout, the one these passes are; the packed layout's passes
are held to the same plain step in ``test_pangeo_vtree_packed.py``. The tree is held to its replay in Python over the
plain step in ``test_pangeo_vtree_work.py``.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, cover, vtree

from _vtree_reference import (PAPER_RULES, library_rules, price, price_act, price_full, replay_tree, resid,
                              run_dense, run_library, same_step)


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


def _both(mem, clo, n, kk, pi0, s0, target, T, kappa=vtree.PRICING_KAPPA, rules=PAPER_RULES, **kw):
    """The library's step in the general layout, whose passes these tests are about (the library takes the packed
    layout up to 65,535 units; ``test_pangeo_vtree_packed.py`` holds that layout to the same plain step), and the
    plain step."""
    marks = kw.pop("marks", None)
    lib = run_library(mem, clo, n, kk, pi0, s0, target, T, kappa, rules=rules, marks=marks, packed=False, **kw)
    ref = run_dense(mem, clo, n, kk, pi0, s0, target, T, kappa, rules=rules, **kw)
    return lib, ref


def _check(mem, clo, n, kk, pi0, s0, target, T, kappa=vtree.PRICING_KAPPA, rules=PAPER_RULES, **kw):
    lib, ref = _both(mem, clo, n, kk, pi0, s0, target, T, kappa, rules, **kw)
    same_step(lib, ref, mem.shape[0] if kw.get("no") is None else kw["no"])
    return lib, ref


def _ill_conditioned(rng, n, C, level, spread, W):
    mem = -np.ones((C, W), dtype=np.int64)
    for j in range(C):
        m = int(rng.integers(1, W + 1))
        mem[j, :m] = rng.choice(n, size=m, replace=False)
    size = (mem >= 0).sum(axis=1)
    pi = level / W * (1.0 + spread * rng.normal(size=n))
    clo = np.array([pi[mem[j, :size[j]]].sum() for j in range(C)]) + level * spread * rng.normal(size=C)
    return mem, clo, pi


def _taken_node(seed, n, Q):
    """A depth-1 node: the cheapest group taken, the groups disjoint from it open, its units covered."""
    pool, root, k = _arm(seed, n, Q)
    first = int(np.argmin(pool.cost))
    taken = set(int(u) for u in pool.members[first] if u >= 0)
    rows = [j for j in range(len(pool)) if not taken & set(int(u) for u in pool.members[j] if u >= 0)]
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k, rows)
    return mem, clo, n, kk - 1, pi0, s0, np.array(sorted(set(range(n)) - taken)), sorted(taken)


_RULES = st.tuples(st.floats(0.01, 2.0), st.floats(1.0, 2.0), st.floats(0.05, 0.95), st.integers(1, 30))


# ----------------------------------------------------------------------------- smoke


def test_smoke_the_fused_step_runs_and_is_the_plain_step():
    pool, root, k = _arm(3, 12, 2)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    lib, _ = _check(mem, clo, n, kk, pi0, s0, np.inf, 50)
    assert np.isfinite(lib["pib"]).all() and lib["sigma"] >= 0.0 and 0 < lib["steps"] <= 50


# ----------------------------------------------------------------------------- the parts


def test_padding_becomes_the_dummy_unit():
    mem = np.array([[0, 3, -1, -1], [2, -1, -1, -1], [1, 2, 3, 4]], dtype=np.int64)
    out = vtree._padded(mem, 5)
    assert out.dtype == np.int64 and out.shape == mem.shape
    assert np.array_equal(out, [[0, 3, 5, 5], [2, 5, 5, 5], [1, 2, 3, 4]])
    assert np.array_equal(mem[0], [0, 3, -1, -1]), "the members are not changed in place"


@settings(max_examples=150, deadline=None)
@given(seed=st.integers(0, 10**6), C=st.integers(0, 40), W=st.integers(1, 8), n=st.integers(1, 200))
def test_property_padding_becomes_the_dummy_unit_and_nothing_else_moves(seed, C, W, n):
    rng = np.random.default_rng(seed)
    mem = np.where(rng.uniform(size=(C, W)) < 0.4, -1, rng.integers(0, n, size=(C, W))).astype(np.int64)
    assert np.array_equal(vtree._padded(mem, n), np.where(mem >= 0, mem, n))


def test_the_units_left_are_listed_in_increasing_order():
    n = 150
    units = np.array([0, 5, 63, 64, 65, 127, 128, 149])
    ul = np.full(n, -7, dtype=np.int64)
    m = vtree._units_left(vtree._mask_of(units, vtree._words(n)), n, ul)
    assert m == units.size and np.array_equal(ul[:m], units)


@settings(max_examples=150, deadline=None)
@given(seed=st.integers(0, 10**6), n=st.integers(1, 260), frac=st.floats(0.0, 1.0))
def test_property_the_units_left_are_the_masks_units_in_order(seed, n, frac):
    rng = np.random.default_rng(seed)
    units = np.flatnonzero(rng.uniform(size=n) < frac)
    ul = np.full(n, -7, dtype=np.int64)
    m = vtree._units_left(vtree._mask_of(units, vtree._words(n)), n, ul)
    assert m == units.size and np.array_equal(ul[:m], units)


def test_the_merge_is_the_sorted_union():
    sup, supj = np.zeros(8, dtype=np.int64), np.full(8, -7, dtype=np.int64)
    opn = np.arange(100, 120, dtype=np.int64)[::-1].copy()
    sup[:3] = [2, 5, 9]
    supj[:3] = opn[[2, 5, 9]]
    ns = vtree._merge_new(sup, supj, 3, np.array([0, 6, 11], dtype=np.int64), 3, opn, 0)
    assert ns == 6 and np.array_equal(sup[:6], [0, 2, 5, 6, 9, 11])
    assert np.array_equal(supj[:6], opn[sup[:6]]), "each position keeps its row"


@settings(max_examples=200, deadline=None)
@given(seed=st.integers(0, 10**6), size=st.integers(0, 60), a=st.floats(0.0, 1.0), b=st.floats(0.0, 1.0),
       o0=st.integers(0, 5))
def test_property_the_merge_is_the_sorted_union(seed, size, a, b, o0):
    rng = np.random.default_rng(seed)
    draw = rng.uniform(size=size)
    old = np.flatnonzero(draw < a * 0.5)
    new = np.flatnonzero((draw >= 0.5) & (draw < 0.5 + b * 0.5))
    opn = rng.permutation(size + o0 + 3).astype(np.int64)
    sup, supj = np.full(size + 1, -7, dtype=np.int64), np.full(size + 1, -7, dtype=np.int64)
    sup[:old.size] = old
    supj[:old.size] = opn[o0 + old]
    ns = vtree._merge_new(sup, supj, old.size, new.astype(np.int64), new.size, opn, o0)
    assert ns == old.size + new.size and np.array_equal(sup[:ns], np.union1d(old, new))
    assert np.array_equal(supj[:ns], opn[o0 + sup[:ns]]), "each position keeps its row"


def _pricing_case(seed=2, n=11, Q=3, units=None):
    pool, root, k = _arm(seed, n, Q)
    mem, clo, n, kk, pi, s = _node(pool, root, k)
    C = mem.shape[0]
    units = np.arange(n) if units is None else units
    uncm = vtree._mask_of(units, vtree._words(n))
    pi = np.where(np.isin(np.arange(n), units), pi, 0.0)
    ul = np.empty(n, dtype=np.int64)
    m = vtree._units_left(uncm, n, ul)
    return mem, vtree._padded(mem, n), clo, n, kk, pi, s, C, uncm, ul, m


def _units_part(pid, s, kk, ul, m):
    """The units' part of z at (pid, s) as the trial loop forms it: s kk, then each unit left's multiplier."""
    z = s * kk
    for q in range(m):
        z += pid[ul[q]]
    return z


def _scratch(C):
    """The pricing passes' marks (clear) and work arrays (garbage), as the step hands them in."""
    return (np.zeros(C, dtype=np.int8), np.full(C, -7, dtype=np.int64), np.full(C, -7, dtype=np.int64),
            np.full(C, np.nan))


def test_the_first_pricing_is_the_plain_pricing():
    mem, memp, clo, n, kk, pi, s, C, uncm, ul, m = _pricing_case()
    opn = np.arange(C, dtype=np.int64)
    xt0, xt = np.zeros(C), np.full(C, np.nan)
    pid = np.append(pi, 0.0)
    z, cmax = vtree._price_first(memp, clo, opn, 0, C, pid, s, ul, m, kk, xt, np.full(C, np.nan))
    assert z == price(mem, clo, opn, 0, C, pi, s, uncm, n, kk, xt0)
    assert np.array_equal(xt, xt0)
    assert cmax == np.abs(clo).max(), "the largest cost magnitude of the open groups, for every full pass"


def test_the_full_pass_prices_like_the_plain_pass_and_lists_the_groups_it_takes_first():
    mem, memp, clo, n, kk, pi, s, C, uncm, ul, m = _pricing_case()
    opn = np.arange(C, dtype=np.int64)
    delta = 0.05
    xt0, r0, rcv0, act0, pf0 = np.zeros(C), np.zeros(n), np.zeros(C), np.zeros(C, dtype=np.int64), np.zeros(n)
    want = price_full(mem, clo, opn, 0, C, pi, s, uncm, n, kk, xt0, r0, rcv0, act0, delta, pf0)
    marks, newp, negp, negv = _scratch(C)
    marked = np.flatnonzero(xt0)[::2]
    marks[marked] = 1
    xt, r = np.full(C, np.nan), np.zeros(n + 1)
    r[ul[:m]] = 1.0
    act, actj = np.full(C, -7, dtype=np.int64), np.full(C, -7, dtype=np.int64)
    pid = np.append(pi, 0.0)
    z, vs, na, nn = vtree._price_full(memp, clo, opn, 0, C, pid, s, _units_part(pid, s, kk, ul, m), kk, xt, r, act,
                                      actj, delta, marks, newp, negp, negv)
    assert (z, vs, na) == want[:3], "the pass's sums and list length"
    assert np.array_equal(xt, xt0) and np.array_equal(r[:n], r0)
    assert np.array_equal(act[:na], act0[:na]), "the active list is every group below delta, in order"
    assert np.array_equal(actj[:na], opn[act[:na]]), "each listed group's row beside its position"
    first = np.setdiff1d(np.flatnonzero(xt0), marked)
    assert nn == first.size and np.array_equal(newp[:nn], first), "the groups taken for the first time, in order"
    assert np.array_equal(np.flatnonzero(marks), np.flatnonzero(xt0)), "every group taken is marked"


def test_the_full_pass_over_an_offset_slice_lists_rows_and_positions():
    mem, memp, clo, n, kk, pi, s, C, uncm, ul, m = _pricing_case(5, 12, 2)
    rng = np.random.default_rng(3)
    sub = np.sort(rng.choice(C, size=C // 2, replace=False)).astype(np.int64)
    opn = np.concatenate([rng.integers(0, C, size=5), sub]).astype(np.int64)
    xt0, r0, rcv0, act0, pf0 = np.zeros(C), np.zeros(n), np.zeros(C), np.zeros(C, dtype=np.int64), np.zeros(n)
    want = price_full(mem, clo, opn, 5, sub.size, pi, s, uncm, n, kk, xt0, r0, rcv0, act0, 0.1, pf0)
    xt, r = np.zeros(C), np.zeros(n + 1)
    r[ul[:m]] = 1.0
    act, actj = np.zeros(C, dtype=np.int64), np.zeros(C, dtype=np.int64)
    pid = np.append(pi, 0.0)
    out = vtree._price_full(memp, clo, opn, 5, sub.size, pid, s, _units_part(pid, s, kk, ul, m), kk, xt, r, act,
                            actj, 0.1, *_scratch(C))
    assert out[:3] == want[:3]
    na = out[2]
    assert np.array_equal(act[:na], act0[:na]) and np.array_equal(actj[:na], sub[act[:na]])


def test_the_active_pass_prices_only_the_listed_groups_like_the_plain_pass():
    mem, memp, clo, n, kk, pi, s, C, uncm, ul, m = _pricing_case()
    opn = np.arange(C, dtype=np.int64)
    rc = np.array([clo[j] - s - sum(pi[u] for u in mem[j] if u >= 0) for j in range(C)])
    listed = np.flatnonzero(rc < 0.0)[::2].astype(np.int64)
    xt0, r0 = np.zeros(C), np.zeros(n)
    want = price_act(mem, clo, opn, 0, listed.size, pi, s, uncm, n, kk, xt0, r0, listed)
    xt, r = np.zeros(C), np.zeros(n + 1)
    r[ul[:m]] = 1.0
    marks, newp, negp, negv = _scratch(C)
    marks[listed[0]] = 1
    pid = np.append(pi, 0.0)
    z, vs, nn = vtree._price_act(memp, clo, listed.size, pid, s, _units_part(pid, s, kk, ul, m), kk, xt, r, listed,
                                 opn[listed], marks, newp, negp, negv)
    assert (z, vs) == want and np.array_equal(xt, xt0) and np.array_equal(r[:n], r0)
    assert nn == listed.size - 1 and np.array_equal(newp[:nn], listed[1:]), "the marked group is not listed again"


def test_the_residual_over_the_support_is_the_plain_residual():
    mem, memp, clo, n, kk, pi, s, C, uncm, ul, m = _pricing_case()
    rng = np.random.default_rng(4)
    opn = np.arange(C, dtype=np.int64)
    sup = np.sort(rng.choice(C, size=C // 3, replace=False)).astype(np.int64)
    x = np.zeros(C)
    x[sup] = rng.uniform(size=sup.size) * (rng.uniform(size=sup.size) < 0.8)
    r0 = np.zeros(n)
    want = resid(mem, opn, 0, C, x, uncm, n, kk, r0)
    r = np.zeros(n + 1)
    assert vtree._resid(memp, opn, 0, sup, sup.size, x, ul, m, kk, r) == want
    assert np.array_equal(r[:n], r0)


def test_covered_units_keep_their_residual_entry():
    # The residual is written on the units left; a covered unit's entry is the step's to clear, and stays as it was.
    mem, memp, clo, n, kk, pi, s, C, uncm, ul, m = _pricing_case(units=np.arange(1, 11))
    r = np.full(n + 1, 3.5)
    vtree._resid(memp, np.arange(C, dtype=np.int64), 0, np.zeros(0, dtype=np.int64), 0, np.zeros(C), ul, m, kk, r)
    assert r[0] == 3.5 and np.all(r[1:n] == 1.0)


# ----------------------------------------------------------------------------- the iterates are unchanged


@pytest.mark.parametrize("seed,n,Q,min_pairs", [(1, 12, 2, 1), (2, 10, 3, 1), (5, 14, 2, 1), (7, 9, 4, 1),
                                               (4, 12, 2, 4)])
@pytest.mark.parametrize("kappa", [0.0, vtree.PRICING_KAPPA])
@pytest.mark.parametrize("finite_target", [True, False])
def test_the_fused_step_is_the_plain_step(seed, n, Q, min_pairs, kappa, finite_target):
    pool, root, k = _arm(seed, n, Q, min_pairs)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    target = float(root.bound) * 1.2 if finite_target else np.inf
    _check(mem, clo, n, kk, pi0, s0, target, 200, kappa)


@pytest.mark.parametrize("rules", [PAPER_RULES, (0.1, 1.3, 0.5, 2), (0.05, 1.3, 0.7, 1), (1.5, 2.0, 0.2, 5)])
def test_the_fused_step_is_the_plain_step_under_other_step_rules(rules):
    pool, root, k = _arm(5, 14, 3)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    _check(mem, clo, n, kk, pi0, s0, np.inf, 150, rules=rules)
    _check(mem, clo, n, kk, pi0, s0, float(root.bound) * 1.1, 150, rules=rules)


def test_the_library_rules_are_the_ones_the_step_is_held_to():
    pool, root, k = _arm(5, 14, 3)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    _check(mem, clo, n, kk, pi0, s0, np.inf, 120, rules=library_rules())


def test_the_fused_step_on_a_node():
    mem, clo, n, kk, pi0, s0, units, taken = _taken_node(6, 14, 3)
    lib, _ = _check(mem, clo, n, kk, pi0, s0, np.inf, 150, units=units)
    assert np.all(lib["pib"][taken] == 0.0), "covered units carry no multiplier"


def test_the_fused_step_over_an_offset_slice_of_the_open_list():
    # The tree hands each depth a slice opn[o0:o0+no] of one buffer; positions index the slice.
    pool, root, k = _arm(2, 12, 2)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    C = mem.shape[0]
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(C, size=C // 2, replace=False)).astype(np.int64)
    opn = np.concatenate([rng.integers(0, C, size=7), sub]).astype(np.int64)
    _check(mem, clo, n, kk, pi0, s0, np.inf, 120, opn=opn, o0=7, no=sub.size)


@pytest.mark.parametrize("level,spread", [(1.0, 1e-3), (1e8, 1e-6), (1e12, 1e-3), (1e15, 1e-1)])
def test_the_fused_step_on_ill_conditioned_inputs(level, spread):
    rng = np.random.default_rng(int(np.log10(level)) + 11)
    n, C, W = 14, 300, 6
    mem, clo, pi = _ill_conditioned(rng, n, C, level, spread, W)
    for kk, s0 in ((0, 0.0), (3, level * spread)):
        _check(mem, clo, n, kk, pi, s0, np.inf, 150)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 14), Q=st.integers(1, 3), min_pairs=st.integers(1, 3),
       T=st.integers(0, 150), kappa=st.floats(0.0, 64.0), scale=st.sampled_from([1.0, 1.2, np.inf]),
       drop=st.integers(0, 3), cover_units=st.integers(0, 3), rules=_RULES)
def test_property_the_fused_step_is_the_plain_step(seed, n, Q, min_pairs, T, kappa, scale, drop, cover_units,
                                                   rules):
    if not columns.feasible(n, Q, min_pairs):
        return
    pool, root, k = _arm(seed, n, Q, min_pairs)
    rng = np.random.default_rng(seed)
    covered = rng.choice(n, size=min(cover_units, n - 1), replace=False)
    fits = [j for j in range(len(pool)) if not set(int(u) for u in pool.members[j] if u >= 0) & set(covered)]
    rows = np.array([j for j in fits if rng.uniform() >= 0.25 * drop / 3], dtype=np.int64)
    if rows.size == 0:
        return
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k, rows)
    pi0 = pi0 * (1.0 + 0.1 * rng.normal(size=n))
    units = np.setdiff1d(np.arange(n), covered)
    _check(mem, clo, n, kk, pi0, s0, float(root.bound) * scale, T, kappa, rules, units=units)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), level=st.sampled_from([1.0, 1e6, 1e12, 1e15]),
       spread=st.sampled_from([1e-9, 1e-6, 1e-3, 1.0]), W=st.integers(1, 6), kk=st.integers(0, 4), rules=_RULES)
def test_property_the_fused_step_on_ill_conditioned_inputs(seed, level, spread, W, kk, rules):
    rng = np.random.default_rng(seed)
    n, C = 12, 120
    mem, clo, pi = _ill_conditioned(rng, n, C, level, spread, W)
    _check(mem, clo, n, kk, pi, level * spread * abs(rng.normal()), np.inf, 80, rules=rules)


# ----------------------------------------------------------------------------- calls in sequence


def test_calls_in_sequence_on_the_same_marks_are_the_plain_steps():
    # The tree reuses one set of marks for every node: marks left set by one call would keep the next call's new
    # positions out of its support.
    marks = np.zeros(0, dtype=np.int8)
    for seed, (n, Q) in enumerate([(12, 2), (12, 2), (10, 3), (12, 2)]):
        pool, root, k = _arm(seed + 20, n, Q)
        mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
        if marks.size < mem.shape[0]:
            marks = np.zeros(mem.shape[0], dtype=np.int8)
        _check(mem, clo, n, kk, pi0, s0, np.inf, 100, marks=marks[:mem.shape[0]])


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), calls=st.lists(st.tuples(st.integers(0, 120), st.sampled_from([0.9, 1.1, np.inf])),
                                                  min_size=2, max_size=5))
def test_property_calls_in_sequence_on_the_same_marks_are_the_plain_steps(seed, calls):
    pool, root, k = _arm(seed % 50, 12, 2)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    marks = np.zeros(mem.shape[0], dtype=np.int8)
    rng = np.random.default_rng(seed)
    for T, scale in calls:
        pi = pi0 * (1.0 + 0.05 * rng.normal(size=n))
        _check(mem, clo, n, kk, pi, s0, float(root.bound) * scale, T, marks=marks)


# ----------------------------------------------------------------------------- the tree


@pytest.mark.parametrize("seed,n,Q,min_pairs", [(2, 12, 2, 1), (3, 11, 3, 1), (8, 14, 2, 3), (13, 70, 1, 1)])
def test_the_tree_is_its_replay_over_the_plain_step(seed, n, Q, min_pairs):
    # One mask word below 65 units, where the child's list is built without a branch, and two above.
    pool, root, k = _arm(seed, n, Q, min_pairs)
    res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8, table_entries=0)
    stopped, best, design, nodes, work = replay_tree(pool, root, np.arange(len(pool)), k, np.inf, vtree.ITERATIONS,
                                                     True)
    assert (res.status == "node_limit") == stopped and res.status == "proved"
    assert (res.nodes, res.upper, res.work) == (nodes, best, work)
    assert sorted(res.rows.tolist()) == design


# The four step rules among the tree's positional arguments, found by name: arguments appended after them
# (the path budget's three) leave the slice where it is.
_TREE_ARGS = list(inspect.signature(getattr(vtree._tree, "py_func", vtree._tree)).parameters)
_RULES_AT = slice(_TREE_ARGS.index("lam0"), _TREE_ARGS.index("nred") + 1)


def test_the_tree_hands_the_rules_to_the_step(monkeypatch):
    seen = []
    real = vtree._tree

    def spy(*args):
        seen.append(tuple(args[_RULES_AT]))
        return real(*args)

    monkeypatch.setattr(vtree, "_tree", spy)
    pool, root, k = _arm(2, 10, 2)
    default = (vtree.STEP_START, vtree.STEP_RAISE, vtree.STEP_CUT, vtree.RED_RUN)
    vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**6)
    monkeypatch.setattr(vtree, "STEP_START", 0.07)
    monkeypatch.setattr(vtree, "STEP_RAISE", 1.4)
    monkeypatch.setattr(vtree, "STEP_CUT", 0.3)
    monkeypatch.setattr(vtree, "RED_RUN", 3)
    vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**6)
    assert seen == [default, (0.07, 1.4, 0.3, 3)], "the rules are read when the search starts"


def test_the_rounds_hand_the_rules_to_every_task(monkeypatch):
    seen = []
    real = vtree._tree

    def spy(*args):
        seen.append(tuple(args[_RULES_AT]))
        return real(*args)

    monkeypatch.setattr(vtree, "_tree", spy)
    monkeypatch.setattr(vtree, "ROUND_CAP", 3)   # tasks stop at their cap, so the rounds hand out more tasks
    monkeypatch.setattr(vtree, "STEP_START", 0.07)
    monkeypatch.setattr(vtree, "STEP_RAISE", 1.4)
    monkeypatch.setattr(vtree, "STEP_CUT", 0.3)
    monkeypatch.setattr(vtree, "RED_RUN", 3)
    pool, root, k = _arm(8, 14, 2, 3)
    res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**6, threads=2)
    assert res.status == "proved" and len(seen) > 1
    assert set(seen) == {(0.07, 1.4, 0.3, 3)}, "every task runs under the rules the search read"


def test_other_rules_change_the_trees_path_and_not_its_answer(monkeypatch):
    pool, root, k = _arm(8, 14, 2, 3)
    a = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8)
    monkeypatch.setattr(vtree, "STEP_START", 0.02)
    monkeypatch.setattr(vtree, "STEP_RAISE", 1.0)
    monkeypatch.setattr(vtree, "STEP_CUT", 0.9)
    monkeypatch.setattr(vtree, "RED_RUN", 50)
    b = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8)
    assert a.status == b.status == "proved" and a.upper == b.upper
    assert (a.nodes, a.work) != (b.nodes, b.work), "the rules reach the kernel"


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(4, 14), Q=st.integers(1, 3), min_pairs=st.integers(1, 3),
       rules=_RULES)
def test_property_any_rules_prove_the_same_optimum(seed, n, Q, min_pairs, rules):
    # The rules move the multipliers, and every multiplier gives a rigorous bound: the tree proves the same optimum
    # under any of them. The design's upper bound is summed in the order its groups were placed, so two trees that
    # reach the same design by different paths can differ in its last bits.
    if not columns.feasible(n, Q, min_pairs):
        return
    pool, root, k = _arm(seed, n, Q, min_pairs)
    a = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8)
    with pytest.MonkeyPatch.context() as mp:
        for name, value in zip(("STEP_START", "STEP_RAISE", "STEP_CUT", "RED_RUN"), rules):
            mp.setattr(vtree, name, value)
        b = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8)
    assert a.status == b.status == "proved"
    assert abs(a.upper - b.upper) <= 1e-12 * max(1.0, abs(a.upper))


# ----------------------------------------------------------------------------- edges


def test_no_steps_prices_once_and_leaves_the_marks_clear():
    pool, root, k = _arm(3, 10, 2)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    lib, _ = _check(mem, clo, n, kk, pi0, s0, np.inf, 0)
    assert lib["steps"] == 0 and lib["priced"] == mem.shape[0]
    assert np.array_equal(lib["pib"], pi0)


def test_a_target_already_met_takes_no_step_and_leaves_the_marks_clear():
    pool, root, k = _arm(3, 10, 2)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    lib, _ = _check(mem, clo, n, kk, pi0, s0, float(root.bound) - 1.0, 50)
    assert lib["steps"] == 0 and lib["priced"] == mem.shape[0]


def test_a_single_group_and_no_cardinality_row():
    mem = np.array([[0, 1, -1, -1]], dtype=np.int64)
    lib, _ = _check(mem, np.array([1.0]), 2, 0, np.array([0.2, 0.3]), 0.0, np.inf, 60)
    assert lib["sigma"] == 0.0


def test_an_empty_minimiser_and_a_zero_step():
    # Costs far above the multipliers: no group is ever negative, the support stays empty and the step stops when
    # the residual vanishes.
    mem = np.array([[0, -1], [1, -1], [0, 1]], dtype=np.int64)
    lib, _ = _check(mem, np.array([10.0, 10.0, 10.0]), 2, 0, np.zeros(2), 0.0, np.inf, 30)
    assert not lib["xbar"].any()


def test_groups_with_no_padding():
    # Every group has W members: the dummy unit is never read.
    mem = np.array([[0, 1], [2, 3], [0, 2], [1, 3], [0, 3], [1, 2]], dtype=np.int64)
    clo = np.array([1.0, 1.2, 0.9, 1.4, 1.1, 1.0])
    _check(mem, clo, 4, 2, np.array([0.3, 0.2, 0.4, 0.1]), 0.05, np.inf, 80)


def test_no_open_groups():
    mem = np.zeros((0, 4), dtype=np.int64)
    lib, _ = _check(mem, np.zeros(0), 3, 1, np.array([1.0, 1.0, 1.0]), 0.0, np.inf, 20)
    assert lib["priced"] == 0 and np.isfinite(lib["pib"]).all()


def test_no_units_left():
    # The tree never bounds a node with every unit covered (that node is a design), but the step returns at once.
    mem = np.zeros((0, 4), dtype=np.int64)
    lib, _ = _check(mem, np.zeros(0), 3, 0, np.array([1.0, 1.0, 1.0]), 0.0, np.inf, 20, units=np.zeros(0, int))
    assert lib["steps"] == 1 and np.all(lib["pib"] == 0.0)


# ----------------------------------------------------------------------------- failures


@pytest.mark.parametrize("name,bad", [("STEP_START", 0.0), ("STEP_START", -0.1), ("STEP_START", 2.5),
                                      ("STEP_START", float("nan")), ("STEP_START", True), ("STEP_RAISE", 0.99),
                                      ("STEP_RAISE", float("inf")), ("STEP_CUT", 0.0), ("STEP_CUT", 1.0),
                                      ("STEP_CUT", float("nan")), ("STEP_CUT", "0.5"), ("RED_RUN", 0),
                                      ("RED_RUN", 2.5), ("RED_RUN", True)])
def test_a_step_rule_that_cannot_move_the_multipliers_is_refused(monkeypatch, name, bad):
    monkeypatch.setattr(vtree, name, bad)
    pool, root, k = _arm(2, 10, 2)
    with pytest.raises(MlsynthConfigError, match=f"vtree.{name}"):
        vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**6)


def test_the_rules_are_checked_before_the_threads_run(monkeypatch):
    monkeypatch.setattr(vtree, "STEP_CUT", 1.5)
    pool, root, k = _arm(2, 10, 2)
    with pytest.raises(MlsynthConfigError, match="vtree.STEP_CUT"):
        vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**6, threads=2)
