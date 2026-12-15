"""PANGEO's scorer skips the splits that a rigorous bound from the Gram matrix proves can be neither a group's
cheapest split nor below its lower bound, and returns main's pool bit for bit.

A group of m markets has up to C(2Q - 1, Q - 1) splits, and the scorer used to compute every split's cost from the
paths, O(mT) each. Each split's cost is bounded from below by its Gram estimate, the split's quadratic form in the
group's block of the Gram matrix of the cross-sectionally de-meaned centred paths, summed from a table of the forms'
weights built once per group size, less a rigorous radius for its rounding. The split of least estimate is scored
first, and a split whose bound exceeds what the best split so far allows is never scored. Groups with fewer than four
splits are scored without the rule. The oracle for the bound is exact rational arithmetic on the panel's doubles
(invariant 9); the oracle for the pool is the scorer with skipping off.
"""
from __future__ import annotations

import math
from fractions import Fraction as Fr

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.utils.pangeo_helpers import columns as C
from mlsynth.utils.pangeo_helpers import streamed as S

KINDS = ("gauss", "factor", "level", "near", "dup", "zero", "tiny", "sub", "edge", "shared", "common")


# --- panels -----------------------------------------------------------------------------------------------------------

def _panel(kind: str, n: int = 9, T: int = 20, seed: int = 0) -> np.ndarray:
    """Panels built to break a Gram-matrix cost: a large common factor with nearly parallel markets, large levels,
    pairs of nearly equal markets, exact duplicates (ties), constant paths, paths whose squares all underflow, and
    paths whose squares and Gram entries are subnormal while the costs stay far above the underflow terms, paths
    whose products round to multiples of the underflow unit, markets that share one path so much larger than
    their differences that the rounding of the centred paths is the size of the costs, and markets that share a path
    10^9 times their differences, which the Gram matrix carries unless the markets' mean path is shifted out."""
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    if kind == "gauss":
        return rng.normal(size=(n, T))
    if kind == "factor":
        f = np.sin(t * 2 * np.pi / 12) + 0.3 * t / max(T, 1)
        load = np.repeat(1 + 0.01 * rng.normal(size=(n + 1) // 2), 2)[:n, None]
        return 1e7 * (1 + rng.uniform(size=(n, 1))) + 1e6 * f * load + 1e-2 * rng.normal(size=(n, T))
    if kind == "level":
        return 1e12 * (1 + rng.uniform(size=(n, 1))) + rng.normal(size=(n, T))
    if kind == "near":
        Y = rng.normal(size=(n, T)) * 1e4
        Y[1::2] = Y[0:n - 1:2][: Y[1::2].shape[0]] + 1e-9 * rng.normal(size=Y[1::2].shape)
        return Y
    if kind == "dup":
        Y = rng.normal(size=(n, T))
        Y[1::2] = Y[0:n - 1:2][: Y[1::2].shape[0]]
        return Y
    if kind == "zero":
        return np.full((n, T), 3.0)
    if kind == "tiny":
        return rng.normal(size=(n, T)) * 2.0 ** -540
    if kind == "sub":
        return rng.normal(size=(n, T)) * 2.0 ** -515
    if kind == "edge":
        return rng.normal(size=(n, T)) * 2.0 ** -537
    if kind == "shared":
        f = 1e8 * np.sin(t * 2 * np.pi / 7 + 0.3)
        return f[None, :] + 1e-8 * rng.normal(size=(n, T))
    if kind == "common":
        f = np.sin(t * 2 * np.pi / 12) + 0.3 * t / max(T, 1)
        return 1e9 * f[None, :] + rng.normal(size=(n, T))
    if kind == "huge":
        return rng.normal(size=(n, T)) * 2.0 ** 500
    raise ValueError(kind)


def _inputs(Y, Q, u=None, borders=None, spend_gap=None, skip=True):
    """The compiled scorer's arguments for the arm of every row of ``Y``, as :func:`.columns.score_columns` builds
    them, and the Gram data."""
    n = Y.shape[0]
    idx = np.arange(n)
    width = max(min(2 * Q, n), 1)
    k = C._prepare(np.asarray(Y, float), "ss_res", None, None, None, None, width)
    uu = np.ones(n) if u is None else np.asarray(u, dtype=float)
    apart, sep = C._borders_by_position(borders, idx, n)
    spend, tau = C._spend_gap_by_position(spend_gap, idx, n)
    gd = C._gram_data(k["A"], uu, width, skip)
    args = (n, Q, 0, k["A"], k["Nu"], k["w"], k["use_w"], k["W"], k["sw"], k["Cc"], k["sc"], k["om"], k["has_cov"],
            uu, k["tot"], k["tot_err"], k["k1t"], k["g_s"], k["g_mu"], k["g_c"], k["gam"], apart, sep, spend, tau,
            C._UNSPLIT, C.count_columns(n, Q)) + C._gram_args(gd)
    return args, k, gd, uu


def _bits(a):
    a = np.asarray(a)
    return a.view(np.int64) if a.dtype == np.float64 else a


def _same(a, b) -> bool:
    return a.shape == b.shape and np.array_equal(_bits(a), _bits(b))


def _both(Y, Q, **kw):
    """The scorer with skipping on and off on the same panel: (on, off), each (members, cost, lo, up, side_a, stats)."""
    on, _, gd, _ = _inputs(Y, Q, skip=True, **kw)
    off, _, _, _ = _inputs(Y, Q, skip=False, **kw)
    return C._score_all(*on), C._score_all(*off), gd


def _assert_same_pool(on, off):
    for name, a, b in zip(("members", "cost", "cost_lo", "cost_up", "side_a"), on[:5], off[:5]):
        assert _same(a, b), f"{name} differs from the scorer without skipping"


def _splits(m: int, Q: int):
    """The masks of a group of m markets' admissible splits, in the scorer's order (position 0 in half A)."""
    out = []
    for size_a in range(1, min(Q, m - 1) + 1):
        if m - size_a > Q:
            continue
        from itertools import combinations
        for rest in combinations(range(1, m), size_a - 1):
            mask = 1
            for p in rest:
                mask |= 1 << p
            out.append(mask)
    return out


def _groups(n: int, Q: int):
    from itertools import combinations
    for m in range(2, min(2 * Q, n) + 1):
        yield from combinations(range(n), m)


# --- exact oracle -----------------------------------------------------------------------------------------------------

def _exact_cost(Y, g, mask, u) -> Fr:
    """The split's exact cost on the panel's doubles: the level-removed sum of squares of sum_p c_p y_p."""
    m = len(g)
    T = Y.shape[1]
    A = [p for p in range(m) if (mask >> p) & 1]
    B = [p for p in range(m) if not (mask >> p) & 1]
    UA = sum(Fr(float(u[g[p]])) for p in A)
    UB = sum(Fr(float(u[g[p]])) for p in B)
    c = {p: Fr(float(u[g[p]])) / UA for p in A}
    c.update({p: -Fr(float(u[g[p]])) / UB for p in B})
    r = [sum(c[p] * Fr(float(Y[g[p], t])) for p in range(m)) for t in range(T)]
    mu = sum(r) / T
    return sum((x - mu) ** 2 for x in r)


def _root_scale(F: Fr) -> int:
    """k with F 4^k >= 2^160, so that an integer square root of F 4^k carries 80 bits."""
    return max(0, (160 - F.numerator.bit_length() + F.denominator.bit_length()) // 2 + 1)


def _sqrt_down(F: Fr) -> Fr:
    """A rational at most sqrt(F), within 2^-79 of it relatively: floor(sqrt(floor(F 4^k))) / 2^k. Exact integer
    arithmetic, since a subnormal F converts to a double with only a few bits."""
    if F <= 0:
        return Fr(0)
    k = _root_scale(F)
    return Fr(math.isqrt((F.numerator << (2 * k)) // F.denominator), 1 << k)


def _sqrt_up(F: Fr) -> Fr:
    """A rational at least sqrt(F), within 2^-79 of it relatively: ceil(sqrt(ceil(F 4^k))) / 2^k."""
    if F <= 0:
        return Fr(0)
    k = _root_scale(F)
    N = -((-F.numerator << (2 * k)) // F.denominator)
    r = math.isqrt(N)
    return Fr(r + (r * r < N), 1 << k)


def _estimate(gd, g, m, u, tabs, unit=None):
    """Every split's Gram estimate for the group ``g[:m]``, in the scorer's order, by the unit-weight table when
    ``unit`` (by default the arm's flag) and by the block tables otherwise."""
    Km, MK, WT, TA, TB, TX = tabs
    K = int(Km[m])
    kmax = MK.shape[1]
    v = np.empty(WT.shape[1])
    QV = np.empty((1, kmax))
    qa, qb, qx = (np.empty(kmax) for _ in range(3))
    rb = np.zeros((1, MK.shape[0]), np.int64)                 # a batch of the one group
    rb[0, :m] = g[:m]
    C._estimates(rb, np.array([m], np.int64), 1, np.ones(1, np.bool_), gd["G"], u,
                 gd["unit"] if unit is None else unit, Km, MK, WT, TA, TB, TX, v, QV, qa, qb, qx)
    return QV[0, :K].copy()


def _exact_form(G, g, m, mask, u) -> tuple:
    """(c*' G c*, sum_pq |c*_p c*_q G_pq|) over the group's block of ``G``, exactly, c* the split's exact weights."""
    A = [p for p in range(m) if (mask >> p) & 1]
    B = [p for p in range(m) if not (mask >> p) & 1]
    UA = sum(Fr(float(u[g[p]])) for p in A)
    UB = sum(Fr(float(u[g[p]])) for p in B)
    c = [Fr(float(u[g[p]])) / UA if (mask >> p) & 1 else -Fr(float(u[g[p]])) / UB for p in range(m)]
    form = Fr(0)
    mass = Fr(0)
    for p in range(m):
        for q in range(m):
            x = c[p] * c[q] * Fr(float(G[g[p], g[q]]))
            form += x
            mass += abs(x)
    return form, mass


# --- smoke ------------------------------------------------------------------------------------------------------------


# --- the rule's reach: no Gram data where no group has SKIP_MIN_SPLITS splits ----------------------------------------

def _split_count(m, Q):
    """The splits of a group of m markets into halves of at most Q, counted by the halves' sizes."""
    return sum(math.comb(m - 1, a - 1) for a in range(1, min(Q, m - 1) + 1) if m - a <= Q)


@pytest.mark.parametrize("Q", [1, 2, 3, 4, 5])
def test_the_rule_reaches_a_width_exactly_when_a_group_has_enough_splits(Q):
    for width in range(0, 2 * Q + 1):
        want = any(_split_count(m, Q) >= C.SKIP_MIN_SPLITS for m in range(3, width + 1))
        assert C._rule_reaches(width, Q) is want, (width, Q)


def _counting_gram(monkeypatch):
    calls = []
    real = C._gram
    monkeypatch.setattr(C, "_gram", lambda *a: calls.append(1) or real(*a))
    return calls


@pytest.mark.parametrize("n, Q, built", [(8, 2, False), (8, 1, False), (3, 3, False), (4, 3, True), (8, 3, True)])
def test_the_gram_data_is_built_only_where_the_rule_can_run(n, Q, built, monkeypatch):
    """At Q = 2 every group has at most three splits, and with three markets at most three, so the rule never runs
    and the Gram data are not built; the pool is the one scoring every split gives either way."""
    calls = _counting_gram(monkeypatch)
    Y = np.random.default_rng(5).normal(size=(n, 12)).cumsum(axis=1)
    pool = C.score_columns(np.arange(n), Y, Q)
    assert bool(calls) is built
    monkeypatch.setattr(C, "SKIP_SPLITS", False)
    off = C.score_columns(np.arange(n), Y, Q)
    for a, b in zip((pool.members, pool.cost, pool.cost_lo, pool.cost_up, pool.side_a),
                    (off.members, off.cost, off.cost_lo, off.cost_up, off.side_a)):
        np.testing.assert_array_equal(a, b)


def test_the_streamed_scorer_builds_no_gram_data_where_the_rule_cannot_run(monkeypatch):
    calls = _counting_gram(monkeypatch)
    Y = np.random.default_rng(6).normal(size=(9, 12)).cumsum(axis=1)
    S.Scorer(np.arange(9), Y, 2)
    assert calls == []
    S.Scorer(np.arange(9), Y, 3)
    assert calls == [1]

def test_score_columns_returns_the_pool_without_skipping(monkeypatch):
    Y = _panel("gauss", n=9, T=20)
    on = C.score_columns(np.arange(9), Y, 3)
    monkeypatch.setattr(C, "SKIP_SPLITS", False)
    off = C.score_columns(np.arange(9), Y, 3)
    for name in ("members", "cost", "cost_lo", "cost_up", "side_a"):
        assert _same(getattr(on, name), getattr(off, name)), name
    assert np.isfinite(on.cost).all()


# --- the pool is main's, bit for bit ------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("Q", [2, 3])
def test_skipping_returns_the_pool_bit_for_bit(kind, Q):
    on, off, _ = _both(_panel(kind, n=9, T=20, seed=1), Q)
    _assert_same_pool(on, off)


@pytest.mark.parametrize("Q", [2, 3])
def test_skipping_with_unit_weights_borders_and_a_spend_gap(Q):
    rng = np.random.default_rng(3)
    n = 9
    Y = _panel("factor", n=n, T=16, seed=3)
    u = rng.uniform(0.5, 3.0, n)
    borders = rng.uniform(size=(n, n)) < 0.25
    borders = borders | borders.T
    np.fill_diagonal(borders, False)
    spend = rng.uniform(1.0, 2.0, n)
    for kw in (dict(u=u), dict(borders=borders), dict(spend_gap=(spend, 0.3)),
               dict(u=u, borders=borders, spend_gap=(spend, 0.3))):
        on, off, _ = _both(Y, Q, **kw)
        _assert_same_pool(on, off)


def test_exact_ties_keep_the_first_split_in_order():
    # duplicated markets make splits whose exact costs tie: the first in the scorer's order is kept, as before,
    # even when the split of least Gram estimate comes later
    Y = _panel("dup", n=8, T=12, seed=5)
    on, off, _ = _both(Y, 3)
    _assert_same_pool(on, off)
    assert on[5][1] > _groups_of_four_or_more(8, 3)   # tied splits cannot be ruled out, so some groups score more


# --- skipping happens -------------------------------------------------------------------------------------------------

def _groups_of_four_or_more(n, Q):
    return sum(math.comb(n, m) for m in range(4, min(2 * Q, n) + 1))


@pytest.mark.parametrize("kind", ["gauss", "factor", "common"])
def test_one_split_is_scored_per_group_when_splits_are_apart(kind):
    # on a panel whose splits' costs are far apart, the split of least estimate is the cheapest and every other
    # split is ruled out by its bound: one split scored per group. "common" needs the shift by the markets' mean
    # path: its markets share a path 10^9 times their differences, which an unshifted Gram matrix carries, and the
    # rounding radius of that matrix swamps the costs, so that every split is scored. The common factor of "factor"
    # is about 70 times its markets' differences, and leaves the radius below the costs either way.
    n, Q = 10, 3
    on, _, gd = _both(_panel(kind, n=n, T=30, seed=2), Q)
    assert gd["skip"]
    stats = on[5]
    groups = _groups_of_four_or_more(n, Q)
    assert groups <= stats[1] <= 1.1 * groups
    assert stats[0] > 5 * stats[1]


@pytest.mark.parametrize("Q", [2, 3])
def test_groups_with_three_splits_are_scored_without_the_bound(Q):
    # a group with three splits (three markets, or four at Q = 2) is cheaper to score whole than to bound: the rule
    # runs on the groups with four or more, and the pool is the same
    n = 8
    on, off, gd = _both(_panel("gauss", n=n, T=20, seed=6), Q)
    assert gd["skip"]
    _assert_same_pool(on, off)
    splits = sum(math.comb(n, m) * len(_splits(m, Q)) for m in range(3, min(2 * Q, n) + 1) if len(_splits(m, Q)) >= 4)
    assert on[5][0] == splits
    assert (on[5][0] == 0) == (Q == 2)


def test_groups_of_two_are_scored_without_the_bound():
    on, _, _ = _both(_panel("gauss", n=6, T=10), 1)
    assert on[5][0] == 0 and on[5][1] == 0          # Q = 1: every group a pair, one split each


@pytest.mark.parametrize("kind", ["huge"])
def test_a_panel_past_the_bound_s_limits_scores_every_split(kind):
    # paths near 2^500 would overflow the Gram matrix's block sums: the bound is off, every split is scored
    on, off, gd = _both(_panel(kind, n=7, T=10), 3)
    assert not gd["skip"]
    _assert_same_pool(on, off)
    assert on[5][0] == 0


def test_a_nan_path_turns_the_bound_off_and_keeps_the_pool():
    Y = _panel("gauss", n=7, T=10)
    Y[3, 4] = np.nan
    on, off, gd = _both(Y, 3)
    assert not gd["skip"]
    _assert_same_pool(on, off)


def test_weights_out_of_range_turn_the_bound_off():
    Y = _panel("gauss", n=7, T=10)
    u = np.ones(7)
    u[2] = 2.0 ** 120
    on, off, gd = _both(Y, 3, u=u)
    assert not gd["skip"]
    _assert_same_pool(on, off)


@pytest.mark.parametrize("obj", [1, 2, 3])
def test_the_kernel_scores_every_split_for_another_objective(obj):
    # the bound is the ss_res cost's: handed Gram data for another objective, the scorer ignores it
    Y = _panel("gauss", n=7, T=10)
    on, k, gd, _ = _inputs(Y, 3, skip=True)
    off, _, _, _ = _inputs(Y, 3, skip=False)
    assert gd["skip"]
    w = np.linspace(0.5, 1.5, 10)
    on, off = list(on), list(off)
    for a in (on, off):
        a[2] = obj
        a[5], a[6], a[7] = w, obj == 2, float(w.sum())
    got, want = C._score_all(*on), C._score_all(*off)
    _assert_same_pool(got, want)
    assert got[5][0] == 0 and got[5][1] == 0


def test_the_sub_panel_s_bound_is_not_trivial():
    # at 2^-515 the Gram entries are subnormal, and the costs still clear R: the bound skips splits there
    on, off, gd = _both(_panel("sub", n=8, T=20, seed=4), 3)
    assert gd["skip"]
    _assert_same_pool(on, off)
    assert on[5][1] < on[5][0]


def test_gram_data_marks_unit_weights():
    k = C._prepare(_panel("gauss", n=5, T=8), "ss_res", None, None, None, None, 4)
    assert C._gram_data(k["A"], np.ones(5), 4, True)["unit"]
    u = np.ones(5)
    u[3] = 1.0 + 2.0 ** -52
    assert not C._gram_data(k["A"], u, 4, True)["unit"]
    assert not C._gram_data(k["A"], np.full(5, 2.0), 4, True)["unit"]


def test_inactive_gram_data_is_off():
    k = C._prepare(_panel("gauss", n=5, T=8), "ss_res", None, None, None, None, 4)
    gd = C._gram_data(k["A"], np.ones(5), 4, False)
    assert not gd["skip"]


# --- the bound is rigorous ----------------------------------------------------------------------------------------------

def _check_bound(Y, A, Nu, Q, u, k1t, g_mu, sw, shift=None, unit=None):
    """Every admissible split of every group of three or more: (sqrt(q - R) - e1)^2 <= E*, checked exactly as
    q - R <= (sqrt_down(E*) + e1)^2, the estimates by the arm's path or, with ``unit`` given, by that one. Returns the
    number of splits checked."""
    n, T = Y.shape
    width = max(min(2 * Q, n), 1)
    gd = C._gram_data(A, u, width, True, shift)
    assert gd["skip"]
    tabs = C._split_tables(width, Q)
    g = np.empty(width, np.int64)
    checked = 0
    for grp in _groups(n, Q):
        m = len(grp)
        if m < 3:
            continue
        g[:m] = grp
        est = _estimate(gd, g, m, u, tabs, unit)
        e_r, e_mu, e1, R = C._group_bounds(g, m, Nu, gd["Nt"], gd["sg"], gd["kapt"], gd["amt"], gd["eta"],
                                           float(k1t[m]), g_mu, sw, T)
        for q, mask in zip(est, _splits(m, Q)):
            E = _exact_cost(Y, list(grp), mask, u)
            lhs = Fr(float(q)) - Fr(float(R))
            assert lhs <= (_sqrt_down(E) + Fr(float(e1))) ** 2, (grp, mask, float(q), float(E))
            checked += 1
    return checked


@pytest.mark.parametrize("kind", ["gauss", "factor", "level", "near", "dup", "tiny", "sub", "edge", "shared",
                                  "common"])
def test_the_gram_bound_is_below_every_split_s_exact_cost(kind):
    Y = _panel(kind, n=6, T=10, seed=11)
    rng = np.random.default_rng(12)
    u = rng.uniform(0.5, 3.0, 6)
    k = C._prepare(Y, "ss_res", None, None, None, None, 6)
    assert _check_bound(Y, k["A"], k["Nu"], 3, u, k["k1t"], k["g_mu"], k["sw"]) > 100


@pytest.mark.parametrize("kind", ["gauss", "factor", "level", "near", "dup", "tiny", "sub", "edge", "shared",
                                  "common"])
@pytest.mark.parametrize("unit", [True, False])
def test_the_gram_bound_holds_with_unit_weights_by_either_path(kind, unit):
    # unit weights take the table of the forms' weights; the block tables must hold on them too
    Y = _panel(kind, n=6, T=10, seed=13)
    k = C._prepare(Y, "ss_res", None, None, None, None, 6)
    assert _check_bound(Y, k["A"], k["Nu"], 3, np.ones(6), k["k1t"], k["g_mu"], k["sw"], unit=unit) > 100


def test_the_bound_holds_for_paths_centred_at_any_level():
    # P removes a constant from each path, so the derivation holds for any levels mu_p; with levels far from the
    # means, the paths' sums over time vary by market and the centring term of the radius is what covers them
    rng = np.random.default_rng(21)
    Y = _panel("gauss", n=6, T=10, seed=21) * 1e3
    mu = Y.mean(axis=1) + rng.normal(size=6) * 1e5
    A = np.ascontiguousarray(Y - mu[:, None])
    Nu = np.sqrt(np.einsum("ij,ij->i", A, A)) * (1.0 + C._gamma(10 + 3))
    k = C._prepare(Y, "ss_res", None, None, None, None, 6)
    assert _check_bound(Y, A, Nu, 3, np.ones(6), k["k1t"], k["g_mu"], k["sw"]) > 100


def test_the_bound_holds_for_any_common_shift():
    # the shift v is subtracted from every path; sum_p c_p = 0 makes it exact for the cost, whatever v is
    Y = _panel("factor", n=6, T=10, seed=31)
    k = C._prepare(Y, "ss_res", None, None, None, None, 6)
    rng = np.random.default_rng(32)
    for shift in (np.zeros(10), rng.normal(size=10) * 1e6, k["A"][2].copy()):
        assert _check_bound(Y, k["A"], k["Nu"], 3, np.ones(6), k["k1t"], k["g_mu"], k["sw"], shift) > 100


@pytest.mark.parametrize("scale", [1e8, 2.0 ** -515, 2.0 ** -537, 2.0 ** -540])
def test_the_time_sums_bound_their_exact_value(scale):
    # sg_p >= |sum_t (A_pt - v_t)| and Nt_p >= ||A_p - v|| exactly, for paths whose sums cancel to far below their
    # size, and for paths whose squares are subnormal, where the squared norm loses up to T eta / 2 to underflow: at
    # 2^-537 the squares round in the subnormals, and at 2^-540 they underflow to zero, where the norm without its
    # T eta term is below the path's, and 0
    rng = np.random.default_rng(41)
    A = rng.normal(size=(20, 50)) * scale
    A -= A.mean(axis=1, keepdims=True)
    gd = C._gram_data(np.ascontiguousarray(A), np.ones(20), 4, True)
    At = A - gd["shift"]
    for p in range(20):
        exact = abs(sum(Fr(float(x)) for x in At[p]))
        assert Fr(float(gd["sg"][p])) >= exact
        assert Fr(float(gd["Nt"][p])) ** 2 >= sum(Fr(float(x)) ** 2 for x in At[p])


@pytest.mark.parametrize("T", [1, 3, 40])
@pytest.mark.parametrize("umin", [1.0, 0.25])
def test_eta_bounds_what_underflow_adds(T, umin):
    # eta_m covers T eta per Gram entry over weights of mass 4, eta / 2 per weighted entry over coefficients of mass
    # at most 4w, and eta / 2 per final product, of which the unit table makes one an entry (P = m(m + 1) / 2), each
    # through the J roundings after it: on short paths and groups of ten, the products are most of it
    width = 10
    rng = np.random.default_rng(111)
    A = rng.normal(size=(12, T))
    u = np.ones(12) if umin == 1.0 else np.concatenate([[umin], rng.uniform(umin, 3.0, 11)])
    gd = C._gram_data(np.ascontiguousarray(A), u, width, True)
    w = 1 / Fr(umin) ** 2
    for m in range(3, width + 1):
        P = m * (m + 1) // 2
        need = (4 * T + 2 * w + max(Fr(3, 2), Fr(P, 2))) * (1 + Fr(C._gamma(m * m + 2 * m + 8))) * Fr(C._ETA)
        assert Fr(float(gd["eta"][m])) >= need, m


def test_the_gram_matrix_is_of_the_shifted_paths():
    k = C._prepare(_panel("factor", n=5, T=12), "ss_res", None, None, None, None, 4)
    gd = C._gram_data(k["A"], np.ones(5), 4, True)
    At = k["A"] - gd["shift"]
    np.testing.assert_allclose(gd["G"], At @ At.T, rtol=1e-12, atol=1e-12 * np.abs(At).max() ** 2)


# --- the estimate -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("Q", [2, 3, 4])
def test_the_split_table_is_the_scorer_s_order(Q):
    width = 2 * Q
    Km, MK, WT, TA, TB, TX = C._split_tables(width, Q)
    for m in range(2, width + 1):
        want = _splits(m, Q)
        assert Km[m] == len(want)
        assert list(MK[m, :Km[m]]) == want


@pytest.mark.parametrize("Q", [2, 3])
def test_the_tables_hold_each_entry_s_weight(Q):
    # entry e = (p, q), p <= q, of the group's block: the unit table holds c_p c_q, doubled off the diagonal, with
    # c_p = 1 / |A| or -1 / |B| rounded once and the product rounded once; the block tables hold 1 on the diagonal and
    # 2 off it in the block of both markets' half, and 1 in the cross block, so each block sum is the block's sum
    width = 2 * Q
    Km, MK, WT, TA, TB, TX = C._split_tables(width, Q)
    for m in range(2, width + 1):
        for k, mask in enumerate(_splits(m, Q)):
            a = bin(mask).count("1")
            b = m - a
            e = 0
            for p in range(m):
                for q in range(p, m):
                    inp, inq = (mask >> p) & 1, (mask >> q) & 1
                    cp = Fr(1, a) if inp else -Fr(1, b)
                    cq = Fr(1, a) if inq else -Fr(1, b)
                    mult = 1 if p == q else 2
                    exact = cp * cq * mult
                    got = Fr(float(WT[m, e, k]))
                    assert abs(got - exact) <= Fr(C._gamma(3)) * abs(exact)
                    assert TA[m, e, k] == (mult if inp and inq else 0)
                    assert TB[m, e, k] == (mult if not inp and not inq else 0)
                    assert TX[m, e, k] == (1 if inp != inq else 0)
                    e += 1
            assert not WT[m, e:, k].any() and not TA[m, e:, k].any()


def _check_estimate(G, n, Q, u, unit):
    """Every split of every group of three or more: |q - c*' G c*| <= gamma_J sum |c*_p c*_q G_pq| + (m^2 + 2 w) eta,
    exactly, J = m^2 + 2m + 8 and w = 1 / min(u)^2: the estimate's own rounding (module docstring, "The bound")."""
    width = max(min(2 * Q, n), 1)
    gd = {"G": G, "unit": unit}
    tabs = C._split_tables(width, Q)
    g = np.empty(width, np.int64)
    w = 1 / Fr(float(u.min())) ** 2
    checked = 0
    for grp in _groups(n, Q):
        m = len(grp)
        if m < 3:
            continue
        g[:m] = grp
        J = m * m + 2 * m + 8
        for q, mask in zip(_estimate(gd, g, m, u, tabs), _splits(m, Q)):
            form, mass = _exact_form(G, g, m, mask, u)
            assert abs(Fr(float(q)) - form) <= Fr(C._gamma(J)) * mass + (m * m + 2 * w) * Fr(C._ETA), (grp, mask)
            checked += 1
    return checked


def _symmetric(rng, n, kind):
    """A Gram-like symmetric matrix: of random paths, of paths sharing a component far larger than their
    differences (the forms cancel to far below the entries), or of paths whose products are subnormal."""
    T = 6
    if kind == "paths":
        X = rng.normal(size=(n, T))
    elif kind == "shared":
        X = 1e8 * rng.normal(size=(1, T)) + 1e-4 * rng.normal(size=(n, T))
    else:
        X = rng.normal(size=(n, T)) * 2.0 ** -530
    G = np.zeros((n, n))
    for p in range(n):
        for q in range(p, n):
            G[p, q] = G[q, p] = float(sum(X[p, t] * X[q, t] for t in range(T)))
    return G


@pytest.mark.parametrize("kind", ["paths", "shared", "subnormal"])
@pytest.mark.parametrize("weighted", [False, True])
def test_the_estimate_is_the_split_s_form_within_its_rounding(kind, weighted):
    rng = np.random.default_rng(101)
    n = 7
    G = _symmetric(rng, n, kind)
    u = rng.uniform(0.25, 4.0, n) if weighted else np.ones(n)
    assert _check_estimate(G, n, 3, u, not weighted) > 300


def test_the_block_tables_hold_for_unit_weights_too():
    # the general path on unit weights computes the same forms, rounded differently, within the same radius
    rng = np.random.default_rng(102)
    G = _symmetric(rng, 7, "shared")
    assert _check_estimate(G, 7, 3, np.ones(7), False) > 300


# --- the threshold ----------------------------------------------------------------------------------------------------

def _threshold_case(rng):
    T = int(rng.integers(2, 400))
    g_s = C._gamma(T + 6)
    e_s = (T * C._ETA) * 2.0
    s_cur = float(rng.choice([0.0, 10.0 ** rng.uniform(-300, 300), 10.0 ** rng.uniform(-8, 8)]))
    e_r = float(s_cur ** 0.5 * 10.0 ** rng.uniform(-16, -6)) if s_cur > 0 else float(10.0 ** rng.uniform(-300, -10))
    e_mu = float(e_r * e_r * rng.uniform(0, 1))
    frac = float(rng.uniform(0, 1))
    lo_cur = C._lo_at(s_cur, e_r * frac, e_mu * frac, e_s, g_s)    # a best split whose error terms are smaller
    e1 = float(e_r * rng.uniform(0, 2))
    R = float(s_cur * 10.0 ** rng.uniform(-16, -10)) + float(rng.uniform(0, 1)) * 1e-300
    return T, g_s, e_s, s_cur, lo_cur, e_r, e_mu, e1, R


def test_the_threshold_proves_both_conditions():
    rng = np.random.default_rng(51)
    raised = 0
    for _ in range(2000):
        T, g_s, e_s, s_cur, lo_cur, e_r, e_mu, e1, R = _threshold_case(rng)
        thr3, sig = C._skip_threshold(s_cur, lo_cur, e_r, e_mu, e1, R, T, g_s)
        assert np.isfinite(thr3)
        assert sig >= s_cur                                           # a skipped split is dearer than the best
        assert C._lo_at(sig, e_r, e_mu, e_s, g_s) >= lo_cur           # and its lower bound not below the least
        raised += sig > s_cur
        thr = C._up_at(sig, e_r, e_s, g_s)
        need = Fr(thr) + 2 * Fr(e1) * _sqrt_up(Fr(thr)) + Fr(e1) ** 2 + Fr(R)
        assert Fr(thr3) >= need                                       # q > thr3 proves E* > thr
    assert raised > 100                                               # the lower-bound condition moved sigma


@pytest.mark.parametrize("s_cur", [np.inf, np.nan])
def test_a_best_split_without_a_finite_cost_skips_nothing(s_cur):
    thr3, sig = C._skip_threshold(s_cur, 0.0, 1e-10, 1e-20, 1e-10, 1e-20, 10, C._gamma(16))
    assert thr3 == np.inf


def test_a_zero_lower_bound_leaves_the_best_cost_as_the_point():
    thr3, sig = C._skip_threshold(5.0, 0.0, 1e-10, 1e-20, 1e-10, 1e-20, 10, C._gamma(16))
    assert sig == 5.0


def test_up_at_and_lo_at_are_traj_s_bounds():
    rng = np.random.default_rng(61)
    for kind in ("gauss", "factor", "level", "tiny"):
        Y = _panel(kind, n=8, T=15, seed=62)
        k = C._prepare(Y, "ss_res", None, None, None, None, 6)
        u = rng.uniform(0.5, 3.0, 8)
        r = np.empty(15)
        T = 15
        e_s = (T * C._ETA) * 2.0
        for _ in range(60):
            m = int(rng.integers(2, 7))
            g = np.sort(rng.choice(8, m, replace=False)).astype(np.int64)
            mask = 1 | int(rng.integers(0, 1 << (m - 1))) << 1
            mask &= (1 << m) - 1
            if mask == (1 << m) - 1:
                mask ^= 1 << (m - 1)
            UA = UB = 0.0
            for p in range(m):
                if (mask >> p) & 1:
                    UA += u[g[p]]
                else:
                    UB += u[g[p]]
            c = np.array([u[g[p]] / UA if (mask >> p) & 1 else -u[g[p]] / UB for p in range(m)])
            k1 = float(k["k1t"][m])
            s, lo, up = C._traj(g, m, c, k["A"], k["Nu"], k["w"], False, k["W"], 1.0, k1, k["g_s"], k["g_mu"], r)
            abs_cn = 0.0
            for p in range(m):
                abs_cn += abs(c[p]) * k["Nu"][g[p]]
            e_r = k1 * abs_cn * 1.0
            rbar = abs_cn * (1.0 + 2.0 * k1)
            e_mu = k["g_mu"] * k["g_mu"] * rbar * rbar * 1.0 * 1.0
            assert _same(np.float64(C._up_at(s, e_r, e_s, k["g_s"])), np.float64(up))
            assert _same(np.float64(C._lo_at(s, e_r, e_mu, e_s, k["g_s"])), np.float64(lo))


def test_the_group_s_error_terms_cover_every_split_s():
    # the bound on sum_p |c_p| Nu_p is 2 max Nu, inflated past the rounding of the weights and of the sum: with
    # equal norms, the computed sum exceeds 2 max Nu itself
    rng = np.random.default_rng(71)
    above = 0
    g_mu = C._gamma(2 * 40 + 4)
    for trial in range(3000):
        m = int(rng.integers(3, 7))
        g = np.arange(m, dtype=np.int64)
        nu = float(10.0 ** rng.uniform(-5, 5))
        Nu = np.full(m, nu) if trial % 2 else nu * rng.uniform(0.5, 1.0, m)
        u = np.ones(m) if trial % 3 else rng.uniform(0.5, 3.0, m)
        k1 = C._k1(m)
        gd_amt = np.array([1.0 + C._gamma(2 * j + 8) for j in range(m + 1)])
        e_r_max, e_mu_max, _, _ = C._group_bounds(g, m, Nu, Nu, np.zeros(m), np.zeros(m + 1), gd_amt,
                                                  np.zeros(m + 1), k1, g_mu, 1.0, 40)
        for mask in _splits(m, 3):
            UA = UB = 0.0
            for p in range(m):
                if (mask >> p) & 1:
                    UA += u[p]
                else:
                    UB += u[p]
            abs_cn = 0.0
            for p in range(m):
                cp = u[p] / UA if (mask >> p) & 1 else -u[p] / UB
                abs_cn += abs(cp) * Nu[p]
            above += abs_cn > 2.0 * Nu.max()
            e_r = k1 * abs_cn * 1.0
            rbar = abs_cn * (1.0 + 2.0 * k1)
            assert e_r_max >= e_r
            assert e_mu_max >= g_mu * g_mu * rbar * rbar * 1.0 * 1.0
    assert above > 0


@pytest.mark.parametrize("kind", ["gauss", "factor", "near", "dup", "level"])
def test_a_skipped_split_is_dearer_and_its_lower_bound_is_not_the_least(kind):
    # the end-to-end claim on every group: each split the threshold rules out costs more than the best split and has
    # a lower bound at least the least of the scored ones
    Q, n, T = 3, 7, 12
    Y = _panel(kind, n=n, T=T, seed=81)
    u = np.random.default_rng(82).uniform(0.5, 3.0, n)
    args, k, gd, uu = _inputs(Y, Q, u=u)
    width = 6
    tabs = C._split_tables(width, Q)
    g = np.empty(width, np.int64)
    r = np.empty(T)
    ruled = 0
    for grp in _groups(n, Q):
        m = len(grp)
        if m < 3:
            continue
        g[:m] = grp
        est = _estimate(gd, g, m, uu, tabs)
        e_r, e_mu, e1, R = C._group_bounds(g, m, k["Nu"], gd["Nt"], gd["sg"], gd["kapt"], gd["amt"], gd["eta"],
                                           float(k["k1t"][m]), k["g_mu"], k["sw"], T)
        res = []
        for q, mask in zip(est, _splits(m, Q)):
            UA = UB = 0.0
            for p in range(m):
                if (mask >> p) & 1:
                    UA += uu[g[p]]
                else:
                    UB += uu[g[p]]
            c = np.array([uu[g[p]] / UA if (mask >> p) & 1 else -uu[g[p]] / UB for p in range(m)])
            s, lo, up = C._traj(g, m, c, k["A"], k["Nu"], k["w"], False, k["W"], 1.0, float(k["k1t"][m]), k["g_s"],
                                k["g_mu"], r)
            res.append((q, s, lo))
        best = min(range(len(res)), key=lambda i: (res[i][1], i))
        thr3, _ = C._skip_threshold(res[best][1], res[best][2], e_r, e_mu, e1, R, T, k["g_s"])
        lo_least = min(x[2] for x in res)
        for q, s, lo in res:
            if q > thr3:
                ruled += 1
                assert s > res[best][1]
                assert lo >= res[best][2] and lo >= lo_least
    assert ruled > 0


# --- properties -------------------------------------------------------------------------------------------------------

@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10 ** 6), n=st.integers(3, 8), Q=st.integers(2, 3), T=st.integers(1, 14),
       kind=st.sampled_from(KINDS), weighted=st.booleans(), bordered=st.booleans(), gap=st.booleans())
def test_property_the_pool_is_bit_for_bit_main_s(seed, n, Q, T, kind, weighted, bordered, gap):
    rng = np.random.default_rng(seed)
    Y = _panel(kind, n=n, T=T, seed=seed)
    kw = {}
    if weighted:
        kw["u"] = rng.uniform(0.25, 4.0, n)
    if bordered:
        b = rng.uniform(size=(n, n)) < 0.3
        b = b | b.T
        np.fill_diagonal(b, False)
        kw["borders"] = b
    if gap:
        kw["spend_gap"] = (rng.uniform(0.5, 2.0, n), float(rng.uniform(0.05, 0.6)))
    on, off, _ = _both(Y, Q, **kw)
    _assert_same_pool(on, off)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10 ** 6), n=st.integers(3, 7), Q=st.integers(2, 3),
       kind=st.sampled_from(["paths", "shared", "subnormal"]), weighted=st.booleans(),
       scale=st.sampled_from([2.0 ** -40, 1.0, 2.0 ** 40]))
def test_property_the_estimate_is_within_its_rounding(seed, n, Q, kind, weighted, scale):
    rng = np.random.default_rng(seed)
    G = _symmetric(rng, n, kind)
    u = rng.uniform(0.25, 4.0, n) * scale if weighted else np.ones(n)
    _check_estimate(G, n, Q, u, not weighted)


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10 ** 6), n=st.integers(3, 12), T=st.integers(1, 40), e=st.integers(-580, 450))
def test_property_the_norm_and_sum_bounds_hold_at_any_scale(seed, n, T, e):
    # Nt_p >= ||A_p - v|| and sg_p >= |sum_t (A_pt - v_t)| exactly at every binary scale of the paths: squares that
    # round in the subnormals or underflow to zero are covered by the T eta under the root, and only paths past
    # the norm limit 2^200 turn the rule off
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, T)) * 2.0 ** e
    A -= A.mean(axis=1, keepdims=True)
    gd = C._gram_data(np.ascontiguousarray(A), np.ones(n), 4, True)
    if not gd["skip"]:
        assert e > 185
        return
    At = A - gd["shift"]
    for p in range(n):
        assert Fr(float(gd["Nt"][p])) ** 2 >= sum(Fr(float(x)) ** 2 for x in At[p])
        assert Fr(float(gd["sg"][p])) >= abs(sum(Fr(float(x)) for x in At[p]))


@settings(max_examples=200, deadline=None)
@given(s=st.floats(0, 1e300), ds=st.floats(0, 1e300), e_r=st.floats(0, 1e100), de=st.floats(0, 1e100),
       e_mu=st.floats(0, 1e200), dm=st.floats(0, 1e200), T=st.integers(1, 10 ** 4))
def test_property_the_bounds_are_monotone(s, ds, e_r, de, e_mu, dm, T):
    g_s = C._gamma(T + 6)
    e_s = (T * C._ETA) * 2.0
    s2 = s + ds
    up1 = C._up_at(s, e_r, e_s, g_s)
    assert C._up_at(s2, e_r, e_s, g_s) >= up1
    assert C._up_at(s, e_r + de, e_s, g_s) >= up1
    lo1 = C._lo_at(s, e_r, e_mu, e_s, g_s)
    assert C._lo_at(s2, e_r, e_mu, e_s, g_s) >= lo1
    assert C._lo_at(s, e_r + de, e_mu, e_s, g_s) <= lo1
    assert C._lo_at(s, e_r, e_mu + dm, e_s, g_s) <= lo1


# --- the streamed path ------------------------------------------------------------------------------------------------

def test_the_streamed_scorer_skips_and_agrees(monkeypatch):
    Y = _panel("factor", n=9, T=16, seed=91)
    rng = np.random.default_rng(92)
    pi = rng.normal(size=9) * 1e5
    rows = np.full((5, 6), -1, np.int64)
    for i, grp in enumerate([(0, 1, 2), (1, 3, 5, 7), (0, 2, 4, 6, 8), (2, 3, 4, 5, 6, 7), (4, 8)]):
        rows[i, :len(grp)] = grp
    out = {}
    for on in (True, False):
        monkeypatch.setattr(C, "SKIP_SPLITS", on)
        sc = S.Scorer(np.arange(9), Y, 3)
        assert bool(sc.args[-1]) == on
        out[on] = (sc.run(0, np.zeros(9), 0.0, keep=50), sc.run(2, pi, 1e4), S._score_rows(rows, *sc.args))
    stats = out[True][0][7]                         # a pass reports the splits admitted and scored
    assert 0 < stats[1] < stats[0] / 3
    assert out[False][0][7][0] == 0 and out[False][0][7][1] == 0
    by_rows = out[True][2][3]                       # and so does a scoring of rows: the groups of four to six
    assert 3 <= by_rows[1] < by_rows[0] / 3
    assert out[False][2][3][0] == 0 and out[False][2][3][1] == 0
    for a, b in zip(out[True][0][:2], out[False][0][:2]):
        assert _same(np.asarray(a), np.asarray(b))
    assert _same(np.float64(out[True][1][3]), np.float64(out[False][1][3]))
    assert _same(np.float64(out[True][1][4]), np.float64(out[False][1][4]))
    for a, b in zip(out[True][2][:3], out[False][2][:3]):
        assert _same(a, b)
    groups = [tuple(int(p) for p in r if p >= 0) for r in rows]
    for a, b in zip(sc.score(groups), out[False][2][:3]):
        assert _same(a, b)


@pytest.mark.parametrize("bordered", [False, True])
def test_the_streamed_collection_skips_and_agrees(bordered, monkeypatch):
    # survivors(): every group whose rigorous reduced cost is at most a threshold, in the pool's order, with its row
    # of the complete pool. Scored by the rule, every field of every group collected is what scoring every split
    # gives, at a threshold that takes every group and at one that takes half; with borders, the scorer first finds
    # the cost a group that cannot split takes
    Y = _panel("factor", n=9, T=16, seed=93)
    rng = np.random.default_rng(94)
    pi = rng.normal(size=9) * 1e5
    borders = None
    if bordered:
        b = rng.uniform(size=(9, 9)) < 0.3
        b = b | b.T
        np.fill_diagonal(b, False)
        borders = b
    out = {}
    for on in (True, False):
        monkeypatch.setattr(C, "SKIP_SPLITS", on)
        sc = S.Scorer(np.arange(9), Y, 3, borders=borders)
        assert bool(sc.args[-1]) == on
        size = int(sc.groups)
        every = S._collect(9, *sc.args, pi, 0.0, np.inf, sc.gwidth, size)
        assert every[7] == size
        thr = float(np.median(every[6]))
        out[on] = (every, S._collect(9, *sc.args, pi, 0.0, thr, sc.gwidth, size))
    for on_run, off_run in zip(out[True], out[False]):
        assert on_run[7] == off_run[7] > 0
        for a, b in zip(on_run[:7], off_run[:7]):
            assert _same(a[:on_run[7]], b[:off_run[7]])
        counts = on_run[8]                          # the splits admitted and scored, as a pass reports them
        assert 0 < counts[1] < counts[0] / (1 if bordered else 3)   # borders refuse most splits before the rule
        assert off_run[8][0] == 0 and off_run[8][1] == 0
