"""PANGEO's scorer is two compiled kernels that inline the same per-group scorers: the stored pool's loop
(:func:`.columns._score_stored`, for :func:`.columns.score_columns`), and :func:`.columns._score_pass`, whose modes are
the streamed passes, the collection of the groups that survive a cutoff and the rescoring of given groups. A design
runs one of the two paths, so it compiles one kernel, and the two read the same scores.

Each kernel takes the split-skipping data as ``None`` wherever the rule cannot run (no group with four or more splits,
another objective, covariates, or the rule off), and numba then compiles a specialization without the rule's code.
The oracle for every mode is the stored pool: each pass, collection and rescoring is a function of its rows, computed
here in Python in the kernel's order of operations, so the comparisons are bit for bit, across the two kernels.
"""
from __future__ import annotations

import contextlib
import itertools
import math
from fractions import Fraction

import numba
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.utils.pangeo_helpers import columns as C
from mlsynth.utils.pangeo_helpers import streamed as S


def _bits(a):
    a = np.asarray(a)
    return a.view(np.int64) if a.dtype == np.float64 else a


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(_bits(a), _bits(b))


@contextlib.contextmanager
def _rule(on: bool):
    old = C.SKIP_SPLITS
    C.SKIP_SPLITS = on
    try:
        yield
    finally:
        C.SKIP_SPLITS = old


def _panel(seed: int, n: int, T: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100.0 + rng.normal(size=(n, T)).cumsum(axis=1)


def _scorer(seed, n, T, Q, weighted=False, bordered=False, gapped=False, **kw) -> S.Scorer:
    rng = np.random.default_rng(seed + 7)
    u = rng.uniform(0.5, 3.0, n) if weighted else None
    borders = None
    if bordered:
        b = rng.uniform(size=(n, n)) < 0.3
        b = b | b.T
        np.fill_diagonal(b, False)
        borders = b
    gap = None
    if gapped:
        spend = rng.uniform(0.1, 3.0, n)            # tight: most pairs cannot split within the gap
        gap = (spend / spend.sum(), 0.05)
    return S.Scorer(np.arange(n), _panel(seed, n, T), Q, unit_weights=u, borders=borders, spend_gap=gap, **kw)


def _pool(sc: S.Scorer):
    """The stored pool of the scorer's arm: (members, cost, lo, up, side_a, splits admitted and scored)."""
    return C._score_all(sc.n, *sc.args[:-8], sc.groups, *sc.args[-8:])


def _groups(members) -> list:
    return [[int(p) for p in row if p >= 0] for row in members]


def _rigorous_rc(lo, groups, pi, sigma, gwidth) -> np.ndarray:
    """:func:`.columns._rc_lower`'s reduced cost of each group, term for term in the kernel's order."""
    out = []
    for lo_i, g in zip(lo, groups):
        rc = lo_i - sigma
        mag = abs(lo_i) + sigma
        for p in g:
            rc -= pi[p]
            mag += abs(pi[p])
        out.append(rc - 2.0 * gwidth * (mag + abs(rc)))
    return np.array(out, dtype=float)


class _Spy:
    """Records the numba types of every call to a kernel, and its split-skipping data (argument ``at``)."""

    def __init__(self, real, at):
        self.real = real
        self.at = at
        self.types = set()
        self.data = []

    def __call__(self, *args):
        self.types.add(tuple(numba.typeof(a) for a in args))
        self.data.append(args[self.at])
        return self.real(*args)


def _spies(monkeypatch):
    """Spies on the two kernels: (the stored pool's, the passes')."""
    stored = _Spy(C._score_stored, 26)
    passes = _Spy(C._score_pass, 28)
    monkeypatch.setattr(C, "_score_stored", stored)
    monkeypatch.setattr(C, "_score_pass", passes)
    return stored, passes


def test_the_kernels_skip_data_are_their_twenty_seventh_and_twenty_ninth_arguments():
    import inspect
    assert list(inspect.signature(C._score_stored.py_func).parameters).index("sk") == 26
    assert list(inspect.signature(C._score_pass.py_func).parameters).index("sk") == 28


# --- one kernel per path ----------------------------------------------------------------------------------------------

def test_each_path_compiles_one_kernel(monkeypatch):
    # the stored pool calls its own loop and never the passes' kernel; the five streamed passes, the collection and
    # the rescoring call the passes' kernel and never the stored pool's, with the same types. Each kernel has one
    # specialization with the rule's data and one without, so a path compiles the per-group scorers once for each
    stored, passes = _spies(monkeypatch)
    Y = _panel(3, 9, 14)
    pi = np.linspace(-1.0, 1.0, 9)
    for Q in (2, 3):
        pool = C.score_columns(np.arange(9), Y, Q)
        assert len(stored.data) == Q - 1 and not passes.data
    for Q in (2, 3):
        sc = S.Scorer(np.arange(9), Y, Q)
        for mode in range(5):
            sc.run(mode, pi, 0.5, keep=4, edges=np.array([-1.0, 0.0, 1.0]))
        sc.score([(0, 1, 2), (3, 4), (2, 4, 6, 8)])
        S._collect(sc.n, *sc.args, pi, 0.5, np.inf, sc.gwidth, pool.members.shape[0])
    assert len(stored.data) == 2 and len(passes.data) == 14
    for spy in (stored, passes):
        assert len(spy.types) == 2
        sk = {t[spy.at] for t in spy.types}
        assert any(isinstance(t, numba.types.NoneType) for t in sk)
        assert any(isinstance(t, numba.types.BaseTuple) for t in sk)


@pytest.mark.parametrize("Q, objective, cov, on, expect", [
    (2, "ss_res", False, True, False),     # every group at Q = 2 has at most three splits
    (3, "ss_res", False, True, True),
    (3, "r2", False, True, False),         # the bound is the ss_res cost's
    (3, "ss_res", True, True, False),      # without covariates
    (3, "ss_res", False, False, False),    # the rule off
])
def test_the_rule_s_data_reach_the_kernels_only_where_it_runs(Q, objective, cov, on, expect, monkeypatch):
    stored, passes = _spies(monkeypatch)
    monkeypatch.setattr(C, "SKIP_SPLITS", on)
    Y = _panel(5, 8, 12)
    kw = dict(objective=objective)
    if cov:
        kw.update(cov=np.random.default_rng(6).normal(size=(8, 2)), cov_scales=np.ones(2))
    C.score_columns(np.arange(8), Y, Q, **kw)
    sc = S.Scorer(np.arange(8), Y, Q, **kw)
    sc.run(0, np.zeros(8), 0.0, keep=3)
    sc.score([(0, 1, 2, 3)])
    S._collect(sc.n, *sc.args, np.zeros(8), 0.0, np.inf, sc.gwidth, sc.groups)
    assert len(stored.data) == 1 and len(passes.data) == 3
    assert all((d is not None) == expect for d in stored.data + passes.data)


def test_the_rule_s_data_are_the_gram_data_and_the_split_tables(monkeypatch):
    stored, passes = _spies(monkeypatch)
    C.score_columns(np.arange(8), _panel(5, 8, 12), 3)
    sc = S.Scorer(np.arange(8), _panel(5, 8, 12), 3)
    sc.score([(0, 1, 2, 3)])
    for gram, tabs in (stored.data[0], passes.data[0]):
        assert len(gram) == 7 and gram[6] is True                 # unit weights
        assert tabs is C._split_tables(6, 3)
    for a, b in zip(stored.data[0][0][:6], passes.data[0][0][:6]):
        assert _same(a, b)                                        # the same Gram data, built for each path


# --- edges ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("on", [True, False])
def test_an_arm_of_one_market_has_no_group_in_any_mode(on):
    with _rule(on):
        sc = S.Scorer(np.arange(1), _panel(1, 1, 6), 2)
    assert sc.groups == 0
    members, cost, lo, up, side, stats = _pool(sc)
    assert members.shape == (0, 1) and cost.size == lo.size == up.size == side.size == 0
    assert stats[0] == 0 and stats[1] == 0
    for mode in range(5):
        vals, rows, cmax, s2, sabs, counts, total, st_ = S._pass(mode, 1, *sc.args, np.zeros(1), 0.0, 1.0, 3, 0.0,
                                                                 np.zeros(2), sc.gwidth)
        assert vals.size == 0 and rows.shape[0] == 0 and total == 0
        assert cmax == 0.0 and s2 == 0.0 and sabs == 0.0 and not counts.any()
    col = S._collect(1, *sc.args, np.zeros(1), 0.0, np.inf, sc.gwidth, 0)
    assert col[7] == 0 and col[0].shape[0] == 0
    out = S._score_rows(np.empty((0, 1), np.int64), *sc.args)
    assert out[0].size == 0 and out[3][0] == 0


def test_no_rows_to_rescore_gives_no_scores():
    sc = S.Scorer(np.arange(7), _panel(2, 7, 9), 3)
    cost, lo, up, stats = S._score_rows(np.empty((0, sc.width), np.int64), *sc.args)
    assert cost.size == lo.size == up.size == 0 and stats[0] == stats[1] == 0


def test_a_market_at_position_zero_is_rescored():
    # a row's markets end at its first -1: position 0 is a market
    sc = S.Scorer(np.arange(7), _panel(4, 7, 9), 3)
    members, cost, lo, up, side, _ = _pool(sc)
    first = [i for i, g in enumerate(_groups(members)) if g[0] == 0]
    got = S._score_rows(members[first].astype(np.int64), *sc.args)
    for a, b in zip(got[:3], (cost[first], lo[first], up[first])):
        assert _same(a, b)



def test_a_group_scored_whole_after_one_the_rule_scored_scores_every_split():
    # rows rescored in any order: a group of three after a group of six finds the six's estimates in the scratch,
    # and still scores each of its splits, as the scorer without the rule scores them
    rows = np.array([[0, 1, 2, 3, 4, 5], [5, 6, 7, -1, -1, -1], [1, 4, 6, -1, -1, -1], [2, 7, -1, -1, -1, -1]])
    for seed in range(20):
        Y = _panel(seed, 8, 10)
        Y[:6] *= 1.0 + 9.0 * (seed % 2)      # the six's splits ten times dearer on odd seeds
        with _rule(True):
            on = S.Scorer(np.arange(8), Y, 3)
        with _rule(False):
            off = S.Scorer(np.arange(8), Y, 3)
        a = S._score_rows(rows, *on.args)
        b = S._score_rows(rows, *off.args)
        for x, y in zip(a[:3], b[:3]):
            assert _same(x, y), seed
        assert a[3][0] == 10 and b[3][0] == 0     # the six's ten splits are the rule's, the rest scored whole


# --- an oracle outside the kernels -----------------------------------------------------------------------------------

def _exact_cost(Y, g, Q, objective):
    """The group's cost in exact rational arithmetic on the panel's doubles: the least over its splits (half A holds
    the group's first unit, and each half at most Q units) of the residual sum of squares of the gap between the
    halves' mean paths about its own mean; for ``r2`` that divided by the average of the halves' sums of squares
    about their means when it is above 1e-12; for ``supergeo_total`` the squared difference of the halves' totals."""
    rows = {i: [Fraction(float(v)) for v in Y[i]] for i in g}
    T = Y.shape[1]
    best = None
    for a in range(1, min(Q, len(g) - 1) + 1):
        if len(g) - a > Q:
            continue
        for rest in itertools.combinations(g[1:], a - 1):
            A = [g[0], *rest]
            B = [u for u in g if u not in A]
            if objective == "supergeo_total":
                d = sum(sum(rows[i]) for i in A) - sum(sum(rows[i]) for i in B)
                s = d * d
            else:
                ma = [sum(rows[i][t] for i in A) / len(A) for t in range(T)]
                mb = [sum(rows[i][t] for i in B) / len(B) for t in range(T)]
                gap = [x - y for x, y in zip(ma, mb)]
                mid = sum(gap) / T
                s = sum((x - mid) ** 2 for x in gap)
                if objective == "r2":
                    tot = sum(sum((x - sum(m) / T) ** 2 for x in m) for m in (ma, mb)) / 2
                    if tot > Fraction(1e-12):
                        s = s / tot
            best = s if best is None or s < best else best
    return best


@pytest.mark.parametrize("objective", ["ss_res", "r2", "supergeo_total"])
@pytest.mark.parametrize("Q", [2, 3])
def test_both_kernels_score_every_group_at_its_exact_cost(objective, Q):
    """Unit: the stored pool's cost of every group, and the streamed kernel's, are its exact cost to 1e-9 relative,
    and its bounds hold the exact cost. The other comparisons here are between the two kernels, which inline one
    per-group scorer, so a fault in that scorer moves both of them alike."""
    n = 6
    Y = _panel(11, n, 8)
    pool = C.score_columns(np.arange(n), Y, Q, objective=objective)
    groups = _groups(pool.members)
    cost, lo, up = S.Scorer(np.arange(n), Y, Q, objective=objective).score(groups)
    assert len(groups) == sum(math.comb(n, m) for m in range(2, min(2 * Q, n) + 1))
    for g, c, c_lo, c_up, c_s in zip(groups, pool.cost, pool.cost_lo, pool.cost_up, cost):
        ex = _exact_cost(Y, g, Q, objective)
        tol = Fraction(1e-9) * max(abs(ex), Fraction(1e-300))
        assert abs(Fraction(float(c)) - ex) <= tol, (g, float(c), float(ex))
        assert abs(Fraction(float(c_s)) - ex) <= tol, (g, float(c_s), float(ex))
        assert Fraction(float(c_lo)) <= ex <= Fraction(float(c_up)), g


# --- every mode reads the pool's scores -------------------------------------------------------------------------------

def _check_modes(sc: S.Scorer, pi: np.ndarray, sigma: float, scale: float):
    members, cost, lo, up, side, stats = _pool(sc)
    N = sc.groups
    assert members.shape == (N, sc.width)
    groups = _groups(members)
    # the rescoring of the pool's rows is the pool, splits admitted and scored included
    got = S._score_rows(members.astype(np.int64), *sc.args)
    for a, b in zip(got, (cost, lo, up, stats)):
        assert _same(a, b)
    # the collection at an infinite cutoff is the pool, each group at its own row, with its rigorous reduced cost
    rc = _rigorous_rc(lo, groups, pi, sigma, sc.gwidth)
    m2, c2, lo2, up2, side2, full, rcs, out, st2 = S._collect(sc.n, *sc.args, pi, sigma, np.inf, sc.gwidth, N)
    assert out == N
    for a, b in zip((m2, c2, lo2, up2, side2, full, rcs, st2), (members, cost, lo, up, side, np.arange(N), rc, stats)):
        assert _same(a, b)
    if N:                                    # a cutoff collects the groups at or below it, in the pool's order
        thr = float(np.median(rc))
        rows = np.flatnonzero(rc <= thr)
        col = S._collect(sc.n, *sc.args, pi, sigma, thr, sc.gwidth, rows.size)
        assert col[7] == rows.size
        for a, b in zip((col[0], col[1], col[5], col[6]), (members[rows], cost[rows], rows, rc[rows])):
            assert _same(a, b)
    keep = max(N, 1)                         # a buffer that never compacts: every group pushed, in order
    p0 = S._pass(0, sc.n, *sc.args, pi, sigma, scale, keep, 0.0, np.zeros(1), sc.gwidth)
    o = np.argsort(cost, kind="mergesort")
    assert _same(p0[0], cost[o]) and _same(p0[1], members[o].astype(np.int64))
    assert p0[2] == max([0.0] + list(cost)) and p0[6] == N and _same(p0[7], stats)
    price = []
    for c, g in zip(cost, groups):
        v = c * scale - sigma
        for p in g:
            v -= pi[p]
        price.append(v)
    price = np.array(price, dtype=float)
    neg = np.flatnonzero(price < -0.0)
    o1 = neg[np.argsort(price[neg], kind="mergesort")]
    p1 = S._pass(1, sc.n, *sc.args, pi, sigma, scale, keep, 0.0, np.zeros(1), sc.gwidth)
    assert _same(p1[0], price[o1]) and _same(p1[1], members[o1].astype(np.int64))
    for k in (1, 2, 3, 5):                   # a full heap: the first k of the stable sort, ties to the earlier group
        a = S._pass(0, sc.n, *sc.args, pi, sigma, scale, k, 0.0, np.zeros(1), sc.gwidth)
        assert _same(a[0], cost[o[:k]]) and _same(a[1], members[o[:k]].astype(np.int64))
        b = S._pass(1, sc.n, *sc.args, pi, sigma, scale, k, 0.0, np.zeros(1), sc.gwidth)
        assert _same(b[0], price[o1[:k]]) and _same(b[1], members[o1[:k]].astype(np.int64))
    t = abs(float(np.median(price))) if N else 0.0
    for tol in (t, -t):                      # a price is kept below -tol, whichever the sign of tol
        sel = np.flatnonzero(price < -tol)
        o2 = sel[np.argsort(price[sel], kind="mergesort")]
        c = S._pass(1, sc.n, *sc.args, pi, sigma, scale, keep, tol, np.zeros(1), sc.gwidth)
        assert _same(c[0], price[o2]) and _same(c[1], members[o2].astype(np.int64))
    assert S._pass(0, sc.n, *sc.args, pi, sigma, scale, 0, 0.0, np.zeros(1), sc.gwidth)[0].size == 0
    s2 = 0.0
    sabs = 0.0
    for v in rc:
        if v < 0.0:
            s2 += v
            sabs += -v
    p2 = S._pass(2, sc.n, *sc.args, pi, sigma, scale, keep, 0.0, np.zeros(1), sc.gwidth)
    assert _same(np.float64(p2[3]), np.float64(s2)) and _same(np.float64(p2[4]), np.float64(sabs))
    edges = np.unique(np.quantile(rc, [0.1, 0.5, 0.9])) if N else np.zeros(1)
    p3 = S._pass(3, sc.n, *sc.args, pi, sigma, scale, keep, 0.0, edges, sc.gwidth)
    assert list(p3[5]) == [int((rc <= e).sum()) for e in edges]
    p4 = S._pass(4, sc.n, *sc.args, pi, sigma, scale, keep, 0.0, np.zeros(1), sc.gwidth)
    assert p4[2] == max([0.0] + [float(u) for u, s in zip(up, side) if s != 0])
    assert p4[6] == N and _same(p4[7], stats)                   # the largest upper bound reads every group
    for p in (p1, p2, p3):                                      # the caps rule groups out: the work only falls
        assert p[6] == N and (p[7][:2] <= stats[:2]).all() and stats[2] == 0
    old = C.PRUNE_GROUPS
    C.PRUNE_GROUPS = False
    try:                                                        # without them, the work is the pool's
        for mode, e in ((1, np.zeros(1)), (2, np.zeros(1)), (3, edges)):
            assert _same(S._pass(mode, sc.n, *sc.args, pi, sigma, scale, keep, 0.0, e, sc.gwidth)[7], stats)
    finally:
        C.PRUNE_GROUPS = old


@pytest.mark.parametrize("Q, on, bordered, gapped", [
    (1, True, False, False), (2, True, False, False), (3, True, False, False), (3, False, False, False),
    (2, True, True, False), (3, True, True, False), (3, True, False, True), (3, True, True, True),
])
def test_every_mode_reads_the_pool_s_scores(Q, on, bordered, gapped):
    # with borders or a spend gap, some groups cannot split and cost what a blocked group costs
    with _rule(on):
        sc = _scorer(11, 8, 10, Q, bordered=bordered, gapped=gapped)
    if bordered or gapped:
        assert (_pool(sc)[4] == 0).any()
    pi = np.random.default_rng(12).normal(size=8) * 5.0
    _check_modes(sc, pi, 0.7, 1.3)


def test_the_rule_scores_fewer_splits_in_every_mode():
    with _rule(True):
        sc = _scorer(13, 8, 10, 3)
    stats = _pool(sc)[5]
    assert 0 < stats[1] < stats[0]
    with _rule(False):
        off = _scorer(13, 8, 10, 3)
    assert _pool(off)[5][0] == 0


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2 ** 31), n=st.integers(2, 8), T=st.integers(1, 9), Q=st.integers(1, 3),
       weighted=st.booleans(), bordered=st.booleans(), gapped=st.booleans(), on=st.booleans(),
       sigma=st.floats(-10, 10), scale=st.floats(0.5, 2.0))
def test_property_every_mode_reads_the_pool_s_scores(seed, n, T, Q, weighted, bordered, gapped, on, sigma, scale):
    with _rule(on):
        sc = _scorer(seed, n, T, Q, weighted, bordered, gapped)
    pi = np.random.default_rng(seed + 1).normal(size=n) * 10.0
    _check_modes(sc, pi, sigma, scale)


# --- the split tables, built by numpy -----------------------------------------------------------------------------------

def _tables_scalar(width: int, Q: int):
    """The split tables one scalar at a time, as the compiled builder made them: the oracle for numpy's."""
    P = max(width * (width + 1) // 2, 1)
    masks = {m: [] for m in range(2, width + 1)}
    for m in masks:
        for size_a in range(1, min(Q, m - 1) + 1):
            if m - size_a > Q:
                continue
            for sel in itertools.combinations(range(1, m), size_a - 1):
                masks[m].append(1 | sum(1 << j for j in sel))
    kmax = max([1] + [len(v) for v in masks.values()])
    Km = np.zeros(width + 1, np.int64)
    MK = np.zeros((width + 1, kmax), np.int64)
    WT, TA, TB, TX = (np.zeros((width + 1, P, kmax)) for _ in range(4))
    for m, mk in masks.items():
        Km[m] = len(mk)
        for K, mask in enumerate(mk):
            MK[m, K] = mask
            size_a = bin(mask).count("1")
            ia = 1.0 / size_a
            ib = 1.0 / (m - size_a)
            e = 0
            for p in range(m):
                ap = (mask >> p) & 1
                cp = ia if ap else -ib
                for q in range(p, m):
                    aq = (mask >> q) & 1
                    cq = ia if aq else -ib
                    twice = 1.0 if p == q else 2.0
                    WT[m, e, K] = (cp * cq) * twice
                    if ap and aq:
                        TA[m, e, K] = twice
                    elif not ap and not aq:
                        TB[m, e, K] = twice
                    else:
                        TX[m, e, K] = 1.0
                    e += 1
    return Km, MK, WT, TA, TB, TX


@settings(max_examples=40, deadline=None)
@given(Q=st.integers(1, 5), extra=st.integers(-10, 0))
def test_property_the_tables_are_the_scalar_tables(Q, extra):
    width = max(2 * Q + extra, 0)
    got = C._split_tables(width, Q)
    for a, b in zip(got, _tables_scalar(width, Q)):
        assert a.dtype == b.dtype and _same(a, b)
    Km, MK = got[0], got[1]
    for m in range(2, width + 1):            # a group of two has its one split: the rule's scorer scores every group
        want = sum(math.comb(m - 1, a - 1) for a in range(1, min(Q, m - 1) + 1) if m - a <= Q)
        assert Km[m] == want == len(set(MK[m, :Km[m]]))
        for mask in MK[m, :Km[m]]:
            a = bin(int(mask)).count("1")
            assert mask & 1 and mask < (1 << m) and a <= Q and m - a <= Q


def test_the_tables_are_built_once_and_read_only():
    a = C._split_tables(6, 3)
    assert C._split_tables(6, 3) is a
    for arr in a:
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[0] = 0


@settings(max_examples=60, deadline=None)
@given(skip=st.booleans(), obj=st.integers(0, 3), has_cov=st.booleans(), Q=st.integers(1, 4))
def test_property_the_rule_s_data_exactly_where_the_rule_runs(skip, obj, has_cov, Q):
    gram = (np.zeros((1, 1)), np.zeros(1), np.zeros(1), np.zeros(9), np.ones(9), np.zeros(9), np.True_, skip)
    sk = C._skip_data(gram, 2 * Q, Q, obj, has_cov)
    assert (sk is not None) == (skip and obj == 0 and not has_cov)
    if sk is not None:
        assert sk[0][6] is True and len(sk[0]) == 7
        assert sk[1] is C._split_tables(2 * Q, Q)


def test_the_heap_breaks_ties_by_the_enumeration_order():
    # duplicated markets make groups of equal cost: the k kept are the first k of a stable sort, the earlier group
    # first among equals, at every k, as the sorted buffer kept them
    Y = _panel(21, 4, 9)
    Y = np.vstack([Y, Y])                    # markets 4 to 7 repeat 0 to 3
    sc = S.Scorer(np.arange(8), Y, 2)
    members, cost, *_ = _pool(sc)
    o = np.argsort(cost, kind="mergesort")
    assert len(set(cost.tolist())) < cost.size
    for k in range(1, cost.size + 2):
        a = S._pass(0, 8, *sc.args, np.zeros(8), 0.0, 1.0, k, 0.0, np.zeros(1), sc.gwidth)
        assert _same(a[0], cost[o[:k]]) and _same(a[1], members[o[:k]].astype(np.int64))


@settings(max_examples=200, deadline=None)
@given(edges=st.lists(st.one_of(st.floats(allow_nan=False), st.just(np.inf), st.just(-np.inf)), max_size=8),
       nans=st.integers(0, 2), v=st.one_of(st.floats(), st.just(np.nan)))
def test_property_the_scalar_search_is_numpy_s(edges, nans, v):
    # the first edge at least v, as np.searchsorted finds it, NaN sorting last on either side
    e = np.array(sorted(edges) + [np.nan] * nans, dtype=float)
    assert C._first_at_least(e, float(v)) == int(np.searchsorted(e, v))
