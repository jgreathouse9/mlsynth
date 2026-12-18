"""The packed layout of the volume tree's step (:mod:`mlsynth.utils.pangeo_helpers.vtree`).

The step's first pricing copies each open group's lower cost to an array in position order and packs the group's
members into 64-bit words, each member as its unit's place among the units left, 16 bits a place: the first four
places in one word (``cm``), any further places four to a word in a row of ``cx``. Every later pass reads a group from
those entries, and the unit loops run over the places with no gather through the list of units left. Place m stands
for every covered unit, for the dummy unit the members are padded with and for each slot past the groups' width; its
multiplier is +0, as theirs is, so subtracting it changes no sum. The multipliers go back to the unit-indexed array
when the step returns.

Each sum keeps its terms and their order, so the step's iterates are those of the step written plainly
(``_vtree_reference.dense_volume``) and of the general layout, bit for bit, at every width. The tests hold the packed
step to both, on benign arms of every width from two to twelve members, ill-conditioned inputs, offset slices of the
open list, nodes with covered units, other step rules, calls in sequence on one set of work arrays, and over
properties' domains. They hold the words to their members' places, the packed bound to the general bound pass and to
the plain one (:func:`vtree._bound_at`), the guard (:func:`vtree._packs`) to the width of a field, and the tree in
either layout to the other. The tree's runs in the packed layout are held to the plain step's replay in
``test_pangeo_vtree_fused.py`` and to enumeration in ``test_pangeo_vtree.py``.
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth.utils.pangeo_helpers import columns, vtree

from _vtree_reference import PAPER_RULES, library_rules, price, run_dense, run_library, same_step


def _panel(seed, n, T=12, levels=5.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)).cumsum(axis=1) + rng.normal(size=(n, 1)) * levels


def _arm(seed, n, Q=2, min_pairs=1):
    pool = columns.score_columns(np.arange(n), _panel(seed, n), Q)
    k = columns.min_groups(n, Q, min_pairs)
    return pool, columns.root_lp(pool, k), k


def _node(pool, root, k, rows=None):
    rows = np.arange(len(pool)) if rows is None else np.asarray(rows, dtype=np.int64)
    n = int(pool.unit_indices.size)
    mem = np.ascontiguousarray(pool.members[rows], dtype=np.int64)
    clo = np.ascontiguousarray(pool.cost_lo[rows], dtype=float)
    return mem, clo, n, k, np.asarray(root.pi, dtype=float).copy(), float(max(root.sigma, 0.0))


def _check(mem, clo, n, kk, pi0, s0, target, T, kappa=vtree.PRICING_KAPPA, rules=PAPER_RULES, **kw):
    """The packed step, the general step at the same width and the plain step agree bit for bit, at any width;
    the library's choice is the packed layout. Returns (packed, general, plain)."""
    marks = kw.pop("marks", None)
    ref = run_dense(mem, clo, n, kk, pi0, s0, target, T, kappa, rules=rules, **kw)
    no = mem.shape[0] if kw.get("no") is None else kw["no"]
    general = run_library(mem, clo, n, kk, pi0, s0, target, T, kappa, rules=rules, packed=False, **kw)
    same_step(general, ref, no)
    assert not general["packed"]
    assert vtree._packs(mem.shape[1], n), "the library packs every width"
    packed = run_library(mem, clo, n, kk, pi0, s0, target, T, kappa, rules=rules, marks=marks, packed=True, **kw)
    same_step(packed, ref, no)
    assert packed["packed"]
    return packed, general, ref


def _ill_conditioned(rng, n, C, level, spread, W=4):
    """Groups of one to W members (at most n) over n units, with costs near the sum of a level's share per
    member: a large shared component and small differences, where cancellation would show."""
    mem = -np.ones((C, W), dtype=np.int64)
    for j in range(C):
        m = int(rng.integers(1, min(W, n) + 1))
        mem[j, :m] = rng.choice(n, size=m, replace=False)
    size = (mem >= 0).sum(axis=1)
    pi = level / W * (1.0 + spread * rng.normal(size=n))
    clo = np.array([pi[mem[j, :size[j]]].sum() for j in range(C)]) + level * spread * rng.normal(size=C)
    return mem, clo, pi


def _taken_node(seed, n, Q=2):
    """A depth-1 node: the cheapest group taken, the groups disjoint from it open, its units covered."""
    pool, root, k = _arm(seed, n, Q)
    first = int(np.argmin(pool.cost))
    taken = set(int(u) for u in pool.members[first] if u >= 0)
    rows = [j for j in range(len(pool)) if not taken & set(int(u) for u in pool.members[j] if u >= 0)]
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k, rows)
    return mem, clo, n, kk - 1, pi0, s0, np.array(sorted(set(range(n)) - taken)), sorted(taken)


def _fields(word):
    """The four places a word holds, lowest field first."""
    w = int(word)
    return [(w >> (16 * f)) & 0xFFFF for f in range(4)]


def _places(cm, cx, i):
    """Every place group i's words hold: the first word's four, then each further word's."""
    out = _fields(cm[i])
    for k in range(cx.shape[1]):
        out += _fields(cx[i, k])
    return out


def _word(places):
    """Four places packed into one word, the first in the lowest field."""
    return np.uint64(sum(int(a) << (16 * f) for f, a in enumerate(places)))


def _extra(W):
    """The words past the first that a group of W members takes."""
    return max(W - 1, 0) // 4


def _first_packed(mem, clo, n, kk, pi, s, units=None, opn=None, o0=0, no=None):
    """The packed first pricing on fresh arrays, as the step hands them in: returns its outputs and the arrays."""
    C = mem.shape[0]
    memp = vtree._padded(np.ascontiguousarray(mem, dtype=np.int64), n)
    units = np.arange(n) if units is None else np.asarray(units)
    uncm = vtree._mask_of(units, vtree._words(n))
    ul = np.full(n, -7, dtype=np.int64)
    m = vtree._units_left(uncm, n, ul)
    opn = np.arange(C, dtype=np.int64) if opn is None else np.asarray(opn, dtype=np.int64)
    no = C if no is None else int(no)
    pos = np.full(n + 1, m, dtype=np.int64)
    pic = np.zeros(n + 1)
    for q in range(m):
        pos[ul[q]] = q
        pic[q] = pi[ul[q]]
    xt, negv, cc = np.full(C, np.nan), np.full(C, np.nan), np.full(C, np.nan)
    cm = np.full(C, 7, dtype=np.uint64)
    cx = np.full((C, _extra(memp.shape[1])), 7, dtype=np.uint64)
    z, cmax = vtree._price_first_packed(memp, clo, opn, o0, no, pic, s, m, kk, xt, negv, cc, cm, cx, pos)
    return dict(z=z, cmax=cmax, xt=xt, cc=cc, cm=cm, cx=cx, pos=pos, pic=pic, ul=ul, m=m, memp=memp, uncm=uncm,
                opn=opn, o0=o0, no=no)


_RULES = st.tuples(st.floats(0.01, 2.0), st.floats(1.0, 2.0), st.floats(0.05, 0.95), st.integers(1, 30))

#: The most units a property draws at each Q, to keep the pool to some thousands of groups.
_MOST_UNITS = {1: 16, 2: 16, 3: 12, 4: 10, 5: 10, 6: 10}


# ----------------------------------------------------------------------------- smoke


def test_smoke_a_q2_step_runs_packed_and_is_the_plain_step():
    pool, root, k = _arm(3, 12)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    lib = run_library(mem, clo, n, kk, pi0, s0, np.inf, 50)
    assert lib["packed"], "the library packs a Q = 2 arm"
    same_step(lib, run_dense(mem, clo, n, kk, pi0, s0, np.inf, 50), mem.shape[0])
    assert np.isfinite(lib["pib"]).all() and lib["sigma"] >= 0.0 and 0 < lib["steps"] <= 50


# ----------------------------------------------------------------------------- the guard


@pytest.mark.parametrize("W,n,want", [(4, 0, True), (4, 1, True), (4, 120, True), (4, 65535, True),
                                      (4, 65536, False), (4, 10**6, False), (2, 10, True), (3, 10, True),
                                      (5, 10, True), (6, 10, True), (8, 10, True), (12, 65535, True),
                                      (12, 65536, False), (2, 65536, False)])
def test_the_layout_is_packed_at_every_width_and_at_most_65535_units(W, n, want):
    assert bool(vtree._packs(W, n)) is want


def test_every_place_fits_a_field():
    # A member is packed as a place of at most m <= n, so the most units packed is the largest 16-bit value.
    assert vtree.PACKED_MAX_UNITS == 2**16 - 1
    assert int(np.uint64(vtree.PACKED_MAX_UNITS) & vtree._M16) == vtree.PACKED_MAX_UNITS


@settings(max_examples=300, deadline=None)
@given(W=st.integers(0, 16), n=st.integers(0, 2**18))
def test_property_the_layout_is_packed_exactly_when_every_place_fits_a_field(W, n):
    packs = bool(vtree._packs(W, n))
    assert packs == (n < 2**16), "the width does not decide the layout; the count of units does"
    if packs:
        assert 4 * 16 <= 64 and n <= 0xFFFF, "every place, m <= n included, fits its 16 bits"


@pytest.mark.parametrize("Q,n", [(3, 10), (1, 8), (2, 3)])
def test_a_tree_of_any_width_takes_the_packed_layout(Q, n):
    pool, root, k = _arm(2, n, Q=Q)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    assert mem.shape[1] == min(2 * Q, n) and run_library(mem, clo, n, kk, pi0, s0, np.inf, 20)["packed"]


@pytest.mark.parametrize("W,n,want", [(4, 0, True), (4, 120, True), (4, 65535, True), (4, 65536, False),
                                      (2, 10, True), (6, 10, True), (12, 70000, False)])
def test_the_layout_tokens_name_one_layout(W, n, want):
    assert vtree._layout(W, n) == ((1, None) if want else (None, 1))


@settings(max_examples=300, deadline=None)
@given(W=st.integers(0, 10), n=st.integers(0, 2**18))
def test_property_exactly_one_layout_token_is_none_and_it_is_the_layout_not_taken(W, n):
    pak, gen = vtree._layout(W, n)
    assert (pak is None) != (gen is None), "one layout is compiled into the tree, never both or neither"
    assert (pak is not None) == bool(vtree._packs(W, n))
    assert all(type(t) is int for t in (pak, gen) if t is not None), "an integer token, typed int64, not a bool"


# ----------------------------------------------------------------------------- one tree for every width

# A fresh process on an empty numba cache searches one arm at each of the given Q and reports which layout's kernels
# were compiled. A layout token typed None prunes its layout's code before typing, so a tree compiles the packed
# kernels alone; a layout chosen by a runtime flag would compile both. Every width runs in the same packed layout,
# with the same argument types, so trees of every width share one compiled tree: automatic Q, which designs Q = 2
# and a larger Q in one process, compiles the tree once. The process reports every kernel compiled for more than one
# signature: an integer constant, or a counter started at a constant, reaches a compiled helper as a literal type
# and compiles a specialization nothing calls, and a layout of its own for some width would compile a second tree.
_PACKED_KERNELS = ("_price_first_packed", "_price_full_packed", "_price_act_packed", "_resid_packed",
                   "_bound_packed")
_GENERAL_KERNELS = ("_price_first", "_price_full", "_price_act", "_resid", "_bound_fast")
_PROBE = r"""
import itertools, json, sys
import numpy as np
from mlsynth.utils.pangeo_helpers import vtree

n = int(sys.argv[1])
if sys.argv[4] == "general":                  # past 65,535 units; forced, as an arm that large is out of reach
    vtree._layout = lambda W, n: (None, 1)
status = []
for Q in map(int, sys.argv[2].split(",")):
    groups = [g for size in range(2, 2 * Q + 1) for g in itertools.combinations(range(n), size)]
    members = np.full((len(groups), 2 * Q), -1, dtype=np.int64)
    for j, g in enumerate(groups):
        members[j, :len(g)] = g
    cost = np.random.default_rng(Q).uniform(1.0, 2.0, len(groups)) * np.array([len(g) for g in groups])

    class Pool:
        unit_indices, cost_lo, cost_up = np.arange(n), cost, cost + 1e-9

        def __len__(self):
            return len(groups)

    Pool.members = members
    root = type("Root", (), {"pi": np.zeros(n), "sigma": 0.0})()
    status.append(vtree.search(Pool(), root, np.arange(len(groups)), 2, np.inf, 10**6).status)
names = sys.argv[3].split(",")
from numba.core.registry import CPUDispatcher
twice = {nm: [str(t) for t in d.signatures] for nm, d in vars(vtree).items()
         if isinstance(d, CPUDispatcher) and len(d.signatures) > 1}
print(json.dumps({"status": status, "compiled": {nm: bool(getattr(vtree, nm).signatures) for nm in names},
                  "twice": twice, "trees": len(vtree._tree.signatures)}))
"""


def _compiled(tmp_path, n, Q, layout="library"):
    import json
    import os
    import pathlib
    import subprocess
    import sys

    root = pathlib.Path(vtree.__file__).resolve().parents[3]          # the checkout these tests import
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "numba"), PYTHONPATH=str(root))
    names = ",".join(_PACKED_KERNELS + _GENERAL_KERNELS)
    out = subprocess.run([sys.executable, "-c", _PROBE, str(n), ",".join(map(str, Q)), names, layout],
                         capture_output=True, text=True, env=env, cwd=str(root), timeout=900)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_a_tree_of_four_members_compiles_the_packed_step_alone(tmp_path):
    got = _compiled(tmp_path, 8, (2,))
    assert got["status"] == ["proved"]
    assert all(got["compiled"][nm] for nm in _PACKED_KERNELS), got["compiled"]
    assert not any(got["compiled"][nm] for nm in _GENERAL_KERNELS), \
        f"the general step was compiled into a tree of four members: {got['compiled']}"
    assert got["twice"] == {}, f"kernels compiled more than once by one search: {got['twice']}"


def test_trees_of_two_four_and_six_members_in_one_process_compile_one_tree(tmp_path):
    got = _compiled(tmp_path, 8, (2, 3, 1))
    assert got["status"] == ["proved"] * 3
    assert got["trees"] == 1, "one compiled tree serves every width"
    assert all(got["compiled"][nm] for nm in _PACKED_KERNELS), got["compiled"]
    assert not any(got["compiled"][nm] for nm in _GENERAL_KERNELS), \
        f"the general step was compiled into a tree of at most 65,535 units: {got['compiled']}"
    assert got["twice"] == {}, f"kernels compiled more than once by searches of three widths: {got['twice']}"


def test_a_tree_in_the_general_layout_compiles_the_general_step_alone(tmp_path):
    # The general layout's tree (past 65,535 units) carries none of the packed kernels: every packed site is
    # pruned on its token, typed None there, as every general site is in the packed tree.
    got = _compiled(tmp_path, 8, (2, 3), layout="general")
    assert got["status"] == ["proved"] * 2
    assert got["trees"] == 1
    assert all(got["compiled"][nm] for nm in _GENERAL_KERNELS), got["compiled"]
    assert not any(got["compiled"][nm] for nm in _PACKED_KERNELS), \
        f"the packed step was compiled into the general layout's tree: {got['compiled']}"
    assert got["twice"] == {}, f"kernels compiled more than once: {got['twice']}"


# ----------------------------------------------------------------------------- the tree in either layout

# Past 65,535 units the tree runs in the general layout. Searching an arm that large is out of reach of a test, so
# the tree's choice is forced (``search`` reads :func:`vtree._layout` when it starts): the general tree's nodes,
# work, bound and design are the packed tree's, at every width.
@pytest.mark.parametrize("seed,n,Q,min_pairs", [(2, 12, 2, 1), (3, 11, 3, 1), (8, 14, 2, 3), (4, 9, 4, 1),
                                                (5, 10, 1, 1), (6, 5, 3, 1), (7, 9, 5, 1)])
def test_the_tree_in_the_general_layout_is_the_tree_in_the_packed_layout(monkeypatch, seed, n, Q, min_pairs):
    pool, root, k = _arm(seed, n, Q, min_pairs)
    keep = np.arange(len(pool))
    assert vtree._layout(pool.members.shape[1], n) == (1, None)
    packed = vtree.search(pool, root, keep, k, np.inf, 10**8, table_entries=0)
    monkeypatch.setattr(vtree, "_layout", lambda W, n: (None, 1))
    general = vtree.search(pool, root, keep, k, np.inf, 10**8, table_entries=0)
    assert packed.status == general.status == "proved"
    assert (packed.nodes, packed.work, packed.upper, packed.lower) == (general.nodes, general.work, general.upper,
                                                                      general.lower)
    assert np.array_equal(np.sort(packed.rows), np.sort(general.rows))


@pytest.mark.parametrize("seed,n,Q", [(3, 11, 3), (7, 9, 5), (2, 10, 2)])
def test_the_tree_hands_the_packed_bound_the_groups_width(monkeypatch, seed, n, Q):
    # The bound's rounding term grows with the members a group subtracts (_bound_packed), so the tree hands it the
    # groups' width. The tree runs here as Python over its compiled helpers, so the call can be read; its result
    # is the compiled tree's.
    pool, root, k = _arm(seed, n, Q)
    keep = np.arange(len(pool))
    compiled = vtree.search(pool, root, keep, k, np.inf, 10**8, table_entries=0)
    widths = []
    bound = vtree._bound_packed

    def _recorded(cc, cm, cx, no, pic, s, m, n_, kk, rcl, W):
        widths.append(int(W))
        return bound(cc, cm, cx, no, pic, s, m, n_, kk, rcl, W)

    monkeypatch.setattr(vtree, "_bound_packed", _recorded)
    monkeypatch.setattr(vtree, "_tree", vtree._tree.py_func)
    run = vtree.search(pool, root, keep, k, np.inf, 10**8, table_entries=0)
    assert widths and set(widths) == {pool.members.shape[1]}, f"the bound was handed widths {sorted(set(widths))}"
    assert (run.status, run.nodes, run.work, run.upper, run.lower) == (compiled.status, compiled.nodes,
                                                                      compiled.work, compiled.upper, compiled.lower)


# ----------------------------------------------------------------------------- the word


@pytest.mark.parametrize("Q,n", [(2, 12), (3, 10), (1, 10), (5, 11), (6, 9)])
def test_the_words_hold_each_members_place_and_the_cost_its_lower_cost(Q, n):
    pool, root, k = _arm(5, n, Q)
    mem, clo, n, kk, pi, s = _node(pool, root, k)
    out = _first_packed(mem, clo, n, kk, pi, s)
    C, W = mem.shape
    m = out["m"]
    assert out["cx"].shape == (C, _extra(W)) and 4 * (1 + _extra(W)) >= W > 4 * _extra(W)
    assert np.array_equal(out["cc"], clo), "the costs in position order"
    for i in range(C):
        want = [int(out["pos"][u]) for u in out["memp"][i]] + [m] * (4 * (1 + _extra(W)) - W)
        assert _places(out["cm"], out["cx"], i) == want, "the places in member order, the slots past W at m"
    assert m == n and np.array_equal(out["pos"][:n], np.arange(n)), "every unit left is its own place"


def test_a_group_past_four_members_holds_its_later_places_four_to_a_word_padded_with_place_m():
    mem = np.array([[0, 1, 2, 3, 4, 5], [6, 2, 7, -1, -1, -1], [8, 3, 1, 5, 9, -1]], dtype=np.int64)
    n = 10
    units = np.array([0, 1, 2, 3, 5, 6, 7, 8, 9])            # 4 covered; unit 5 is place 4, unit 9 place 8
    out = _first_packed(mem, np.array([1.0, 2.0, 3.0]), n, 2, np.arange(1.0, 11.0), 0.25, units=units)
    m = out["m"]
    assert m == 9 and out["cx"].shape == (3, 1)
    assert _fields(out["cm"][0]) == [0, 1, 2, 3] and _fields(out["cx"][0, 0]) == [m, 4, m, m]
    assert _fields(out["cm"][1]) == [5, 2, 6, m] and _fields(out["cx"][1, 0]) == [m, m, m, m]
    assert _fields(out["cm"][2]) == [7, 3, 1, 4] and _fields(out["cx"][2, 0]) == [8, m, m, m]
    assert out["pic"][m] == 0.0, "place m carries no multiplier"


def test_a_group_of_nine_members_takes_two_further_words():
    mem = np.arange(9, dtype=np.int64)[None, :]
    out = _first_packed(mem, np.array([1.0]), 9, 1, np.ones(9), 0.0)
    m = out["m"]
    assert out["cx"].shape == (1, 2)
    assert _places(out["cm"], out["cx"], 0) == list(range(9)) + [m] * 3


def test_a_group_of_two_members_fills_its_word_with_place_m():
    mem = np.array([[0, 1], [2, -1]], dtype=np.int64)
    out = _first_packed(mem, np.array([1.0, 0.5]), 3, 1, np.array([0.5, 1.5, 2.5]), 0.0)
    m = out["m"]
    assert m == 3 and out["cx"].shape == (2, 0)
    assert _fields(out["cm"][0]) == [0, 1, m, m] and _fields(out["cm"][1]) == [2, m, m, m]


def test_a_covered_member_and_the_padding_take_place_m():
    mem = np.array([[0, 1, -1, -1], [2, 3, 4, -1], [1, 4, 5, 6], [6, -1, -1, -1]], dtype=np.int64)
    clo = np.array([1.0, 2.0, 3.0, 0.5])
    n = 7
    pi = np.arange(1.0, 8.0)
    units = np.array([0, 2, 3, 5])                    # 1, 4 and 6 covered
    out = _first_packed(mem, clo, n, 2, pi, 0.25, units=units)
    m = out["m"]
    assert m == 4 and np.array_equal(out["ul"][:m], units)
    assert _fields(out["cm"][0]) == [0, m, m, m], "a covered unit (1) and the padding take place m"
    assert _fields(out["cm"][1]) == [1, 2, m, m]
    assert _fields(out["cm"][2]) == [m, m, 3, m]
    assert _fields(out["cm"][3]) == [m, m, m, m], "a group of a covered unit alone is all place m"
    assert out["pic"][m] == 0.0 and np.array_equal(out["pic"][:m], pi[units]), "place m carries no multiplier"


@pytest.mark.parametrize("Q,n", [(2, 14), (3, 11), (1, 10)])
def test_the_packed_first_pricing_is_the_plain_pricing(Q, n):
    mem, clo, n, kk, pi0, s0, units, taken = _taken_node(6, n, Q)
    pi = np.where(np.isin(np.arange(n), units), pi0, 0.0)
    out = _first_packed(mem, clo, n, kk, pi, s0, units=units)
    xt0 = np.zeros(mem.shape[0])
    assert out["z"] == price(mem, clo, out["opn"], 0, mem.shape[0], pi, s0, out["uncm"], n, kk, xt0)
    assert np.array_equal(out["xt"], xt0) and out["cmax"] == np.abs(clo).max()


@pytest.mark.parametrize("Q", [2, 3])
def test_the_packed_word_over_an_offset_slice_follows_the_slice(Q):
    pool, root, k = _arm(2, 12, Q)
    mem, clo, n, kk, pi, s = _node(pool, root, k)
    C = mem.shape[0]
    rng = np.random.default_rng(1)
    sub = np.sort(rng.choice(C, size=C // 3, replace=False)).astype(np.int64)
    opn = np.concatenate([rng.integers(0, C, size=4), sub]).astype(np.int64)
    out = _first_packed(mem, clo, n, kk, pi, s, opn=opn, o0=4, no=sub.size)
    assert np.array_equal(out["cc"][:sub.size], clo[sub])
    pad = [out["m"]] * (4 * (1 + _extra(mem.shape[1])) - mem.shape[1])
    for i, j in enumerate(sub):
        assert _places(out["cm"], out["cx"], i) == [int(out["pos"][u]) for u in out["memp"][j]] + pad


@settings(max_examples=150, deadline=None)
@given(seed=st.integers(0, 10**6), n=st.integers(1, 300), C=st.integers(0, 60), frac=st.floats(0.0, 1.0),
       W=st.integers(1, 13))
def test_property_the_words_decode_to_the_members_places(seed, n, C, frac, W):
    rng = np.random.default_rng(seed)
    mem = np.where(rng.uniform(size=(C, W)) < 0.3, -1, rng.integers(0, n, size=(C, W))).astype(np.int64)
    clo = rng.normal(size=C)
    units = np.flatnonzero(rng.uniform(size=n) < frac)
    out = _first_packed(mem, clo, n, int(rng.integers(0, 4)), rng.normal(size=n), abs(rng.normal()), units=units)
    m = out["m"]
    place = {int(u): q for q, u in enumerate(units)}
    pad = [m] * (4 * (1 + _extra(W)) - W)
    for i in range(C):
        want = [place.get(int(u), m) if u >= 0 else m for u in mem[i]] + pad
        assert _places(out["cm"], out["cx"], i) == want
    assert np.array_equal(out["cc"], clo)


# ----------------------------------------------------------------------------- a group's places, read back


@pytest.mark.parametrize("nx", [0, 1, 2])
def test_take_subtracts_at_every_slot_of_a_groups_words_in_slot_order(nx):
    rng = np.random.default_rng(nx)
    m, C = 9, 3
    places = rng.integers(0, m + 1, size=(C, 4 * (1 + nx)))
    places[1, -1] = m                                       # a pad slot, at place m
    cm = np.array([_word(p[:4]) for p in places], dtype=np.uint64)
    cx = np.array([[_word(p[4 * (k + 1):4 * (k + 2)]) for k in range(nx)] for p in places],
                  dtype=np.uint64).reshape(C, nx)
    r = rng.normal(size=m + 1)
    want = r.copy()
    for a in places[1]:
        want[a] -= 0.75
    vtree._take(cm, cx, 1, nx, r, 0.75)
    assert np.array_equal(r, want), "each slot's place, in slot order, a pad slot's at m"


@settings(max_examples=100, deadline=None)
@given(seed=st.integers(0, 10**6), nx=st.integers(0, 3), m=st.integers(0, 60), x=st.floats(-1e6, 1e6))
def test_property_take_is_the_subtraction_at_each_place_the_words_hold(seed, nx, m, x):
    rng = np.random.default_rng(seed)
    C = int(rng.integers(1, 5))
    places = rng.integers(0, m + 1, size=(C, 4 * (1 + nx)))
    cm = np.array([_word(p[:4]) for p in places], dtype=np.uint64)
    cx = np.array([[_word(p[4 * (k + 1):4 * (k + 2)]) for k in range(nx)] for p in places],
                  dtype=np.uint64).reshape(C, nx)
    i = int(rng.integers(0, C))
    r = rng.normal(size=m + 1)
    want = r.copy()
    for a in places[i]:
        want[a] -= x
    vtree._take(cm, cx, i, nx, r, x)
    assert np.array_equal(r, want)


# ----------------------------------------------------------------------------- the bound


def _bounds(mem, clo, n, kk, pi, s, units=None):
    """The packed bound, the general bound pass and the plain one at (pi, s): each (bound, rcl)."""
    C = mem.shape[0]
    out = _first_packed(mem, clo, n, kk, pi, s, units=units)
    ul, m, memp, uncm, opn = out["ul"], out["m"], out["memp"], out["uncm"], out["opn"]
    pid = np.zeros(n + 1)
    pid[ul[:m]] = pi[ul[:m]]
    rp, rf, ra = np.full(C, np.nan), np.full(C, np.nan), np.full(C, np.nan)
    Lp = vtree._bound_packed(out["cc"], out["cm"], out["cx"], C, out["pic"], s, m, n, kk, rp, memp.shape[1])
    Lf = vtree._bound_fast(memp, clo, opn, 0, C, pid, s, ul, m, n, kk, rf)
    La = vtree._bound_at(np.ascontiguousarray(mem, dtype=np.int64), clo, opn, 0, C, pid[:n], s, uncm, n, kk, ra)
    return (Lp, rp), (Lf, rf), (La, ra)


def _same_bound(b):
    (Lp, rp), (Lf, rf), (La, ra) = b
    assert Lp == Lf == La, "the bound"
    assert np.array_equal(rp, rf) and np.array_equal(rp, ra), "every group's reduced cost's lower end"


@pytest.mark.parametrize("Q,n", [(2, 14), (3, 11), (1, 12), (4, 10), (6, 9)])
def test_the_packed_bound_is_the_plain_bound(Q, n):
    pool, root, k = _arm(7, n, Q)
    mem, clo, n, kk, pi, s = _node(pool, root, k)
    _same_bound(_bounds(mem, clo, n, kk, pi, s))


@pytest.mark.parametrize("Q,n", [(2, 14), (3, 11)])
def test_the_packed_bound_on_a_node_with_covered_units(Q, n):
    mem, clo, n, kk, pi0, s0, units, taken = _taken_node(4, n, Q)
    _same_bound(_bounds(mem, clo, n, kk, pi0, s0, units=units))


def test_the_packed_bound_takes_the_rounding_of_the_groups_width():
    # Six members' reduced costs carry gamma_12 of their terms' magnitudes; four members' constant there
    # would put every lower end above the general bound's.
    pool, root, k = _arm(3, 10, 3)
    mem, clo, n, kk, pi, s = _node(pool, root, k)
    (Lp, rp), (Lf, rf), _ = _bounds(mem, clo, n, kk, pi, s)
    assert mem.shape[1] == 6 and Lp == Lf and np.array_equal(rp, rf)
    out = _first_packed(mem, clo, n, kk, pi, s)
    r4 = np.full(mem.shape[0], np.nan)
    L4 = vtree._bound_packed(out["cc"], out["cm"], out["cx"], mem.shape[0], out["pic"], s, out["m"], n, kk, r4, 4)
    assert np.all(r4 >= rp) and np.any(r4 > rp) and L4 >= Lp, "the width's rounding constant enters each lower end"


@pytest.mark.parametrize("level,spread", [(1.0, 1e-3), (1e8, 1e-6), (1e12, 1e-9), (1e15, 1e-1)])
@pytest.mark.parametrize("W", [2, 4, 6, 9, 12])
def test_the_packed_bound_on_ill_conditioned_inputs(level, spread, W):
    rng = np.random.default_rng(int(np.log10(level)) + 3)
    mem, clo, pi = _ill_conditioned(rng, 16, 200, level, spread, W)
    for kk, s in ((0, 0.0), (3, level * spread)):
        _same_bound(_bounds(mem, clo, 16, kk, pi, s))


@settings(max_examples=100, deadline=None)
@given(seed=st.integers(0, 10**6), level=st.sampled_from([1.0, 1e6, 1e12, 1e15]),
       spread=st.sampled_from([1e-9, 1e-6, 1e-3, 1.0]), kk=st.integers(0, 4), frac=st.floats(0.0, 1.0),
       W=st.integers(1, 13))
def test_property_the_packed_bound_is_the_plain_bound(seed, level, spread, kk, frac, W):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 30))
    mem, clo, pi = _ill_conditioned(rng, n, int(rng.integers(0, 80)), level, spread, W)
    units = np.flatnonzero(rng.uniform(size=n) < frac)
    pi = np.where(np.isin(np.arange(n), units), pi, 0.0)
    _same_bound(_bounds(mem, clo, n, kk, pi, level * spread * abs(rng.normal()), units=units))


# ----------------------------------------------------------------------------- the iterates are unchanged


@pytest.mark.parametrize("seed,n,min_pairs", [(1, 12, 1), (5, 14, 1), (4, 12, 4), (9, 16, 2), (11, 8, 1)])
@pytest.mark.parametrize("kappa", [0.0, vtree.PRICING_KAPPA])
@pytest.mark.parametrize("finite_target", [True, False])
def test_the_packed_step_is_the_plain_step(seed, n, min_pairs, kappa, finite_target):
    pool, root, k = _arm(seed, n, 2, min_pairs)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    target = float(root.bound) * 1.2 if finite_target else np.inf
    packed, general, _ = _check(mem, clo, n, kk, pi0, s0, target, 200, kappa)
    assert np.array_equal(packed["xbar"][:mem.shape[0]], general["xbar"][:mem.shape[0]])


@pytest.mark.parametrize("Q,n", [(1, 10), (2, 5), (3, 5), (3, 10), (3, 12), (4, 9), (5, 9), (5, 11), (6, 12)])
@pytest.mark.parametrize("kappa", [0.0, vtree.PRICING_KAPPA])
def test_the_packed_step_is_the_plain_step_at_every_width(Q, n, kappa):
    pool, root, k = _arm(Q + n, n, Q)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    assert mem.shape[1] == min(2 * Q, n)
    for target in (np.inf, float(root.bound) * 1.2):
        packed, general, _ = _check(mem, clo, n, kk, pi0, s0, target, 150, kappa)
        assert packed["steps"] > 0 and np.array_equal(packed["xbar"][:mem.shape[0]], general["xbar"][:mem.shape[0]])


@pytest.mark.parametrize("rules", [PAPER_RULES, (0.1, 1.3, 0.5, 2), (0.05, 1.3, 0.7, 1), (1.5, 2.0, 0.2, 5)])
def test_the_packed_step_is_the_plain_step_under_other_step_rules(rules):
    pool, root, k = _arm(5, 14)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    _check(mem, clo, n, kk, pi0, s0, np.inf, 150, rules=rules)
    _check(mem, clo, n, kk, pi0, s0, float(root.bound) * 1.1, 150, rules=library_rules())


@pytest.mark.parametrize("Q,n", [(2, 14), (3, 11), (5, 10)])
def test_the_packed_step_on_a_node_writes_the_multipliers_back_by_unit(Q, n):
    mem, clo, n, kk, pi0, s0, units, taken = _taken_node(6, n, Q)
    packed, general, ref = _check(mem, clo, n, kk, pi0, s0, np.inf, 150, units=units)
    assert packed["steps"] > 0
    assert np.all(packed["pib"][taken] == 0.0), "covered units carry no multiplier"
    assert np.array_equal(packed["pib"], ref["pib"]), "each unit's multiplier at its unit"
    assert packed["pic"][packed["left"].size] == 0.0, "place m keeps no multiplier"


@pytest.mark.parametrize("Q", [2, 3])
def test_the_packed_step_over_an_offset_slice_of_the_open_list(Q):
    pool, root, k = _arm(2, 12, Q)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    C = mem.shape[0]
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(C, size=C // 2, replace=False)).astype(np.int64)
    opn = np.concatenate([rng.integers(0, C, size=7), sub]).astype(np.int64)
    packed, _, _ = _check(mem, clo, n, kk, pi0, s0, np.inf, 120, opn=opn, o0=7, no=sub.size)
    sup = packed["sup"]
    ns = int(np.argmax(sup == -7)) if (sup == -7).any() else sup.size     # entries past the support keep -7
    assert ns > 0 and np.all(np.diff(sup[:ns]) > 0), "the support, in increasing order"
    assert np.array_equal(packed["supj"][:ns], opn[7 + sup[:ns]]), "each support position keeps its row"


@pytest.mark.parametrize("level,spread", [(1.0, 1e-3), (1e8, 1e-6), (1e12, 1e-3), (1e15, 1e-1)])
@pytest.mark.parametrize("W", [3, 4, 6, 10])
def test_the_packed_step_on_ill_conditioned_inputs(level, spread, W):
    rng = np.random.default_rng(int(np.log10(level)) + 17)
    mem, clo, pi = _ill_conditioned(rng, 14, 300, level, spread, W)
    for kk, s0 in ((0, 0.0), (3, level * spread)):
        _check(mem, clo, 14, kk, pi, s0, np.inf, 150)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), n=st.integers(2, 16), Q=st.integers(1, 6), min_pairs=st.integers(1, 3),
       T=st.integers(0, 150), kappa=st.floats(0.0, 64.0), scale=st.sampled_from([1.0, 1.2, np.inf]),
       drop=st.integers(0, 3), cover_units=st.integers(0, 4), rules=_RULES)
def test_property_the_packed_step_is_the_plain_step(seed, n, Q, min_pairs, T, kappa, scale, drop, cover_units, rules):
    n = min(n, _MOST_UNITS[Q])                  # the pool grows as the sum of binomials up to 2Q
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


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), level=st.sampled_from([1.0, 1e6, 1e12, 1e15]),
       spread=st.sampled_from([1e-9, 1e-6, 1e-3, 1.0]), kk=st.integers(0, 4), frac=st.floats(0.0, 1.0),
       rules=_RULES, W=st.integers(1, 13))
def test_property_the_packed_step_on_ill_conditioned_inputs(seed, level, spread, kk, frac, rules, W):
    """The step's contract, as the tree calls it: the open groups hold units left only (a group with a covered unit
    is never open below the node that covered it)."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 20))
    mem, clo, pi = _ill_conditioned(rng, n, int(rng.integers(1, 120)), level, spread, W)
    units = np.flatnonzero(rng.uniform(size=n) < frac)
    left = set(int(u) for u in units)
    opn = np.array([j for j in range(mem.shape[0]) if set(int(u) for u in mem[j] if u >= 0) <= left], dtype=np.int64)
    _check(mem, clo, n, kk, pi, level * spread * abs(rng.normal()), np.inf, 80, rules=rules, units=units, opn=opn,
           no=opn.size)


# ----------------------------------------------------------------------------- calls in sequence


@pytest.mark.parametrize("Q,sizes", [(2, (12, 16, 10, 16, 12)), (3, (10, 12, 9, 12, 10))])
def test_calls_in_sequence_on_one_set_of_arrays_are_the_plain_steps(Q, sizes):
    # The tree hands every node the same work arrays: what one call leaves in the costs, the words, the places and
    # the multipliers by place must not reach the next.
    C, n = 4000, 16
    arrays = dict(cc=np.full(C, np.nan), cm=np.full(C, 7, dtype=np.uint64), pic=np.full(n + 1, np.nan),
                  pos=np.full(n + 1, -7, dtype=np.int64), cx=np.full((C, _extra(2 * Q)), 7, dtype=np.uint64))
    for seed, (nn, cover) in enumerate(zip(sizes, (0, 3, 0, 5, 2))):
        pool, root, k = _arm(seed + 30, nn, Q)
        rng = np.random.default_rng(seed)
        covered = rng.choice(nn, size=cover, replace=False)
        rows = [j for j in range(len(pool)) if not set(int(u) for u in pool.members[j] if u >= 0) & set(covered)]
        mem, clo, nn, kk, pi0, s0 = _node(pool, root, k, rows)
        units = np.setdiff1d(np.arange(nn), covered)
        fresh = run_library(mem, clo, nn, kk, pi0, s0, np.inf, 100, units=units, packed=True)
        reused = _run_on(arrays, mem, clo, nn, kk, pi0, s0, np.inf, 100, units)
        same_step(reused, run_dense(mem, clo, nn, kk, pi0, s0, np.inf, 100, units=units), mem.shape[0])
        assert np.array_equal(reused["pib"], fresh["pib"]) and reused["steps"] == fresh["steps"]


def _run_on(arrays, mem, clo, n, kk, pi0, s0, target, T, units):
    """The packed step with the costs, words, places and multipliers by place taken from ``arrays``, as the tree
    reuses them from node to node; the other arrays as ``run_library`` makes them. The groups are of the width the
    further words were made for (``arrays["cx"]``), as one tree's are."""
    C = mem.shape[0]
    memp = vtree._padded(np.ascontiguousarray(mem, dtype=np.int64), n)
    uncm = vtree._mask_of(units, vtree._words(n))
    ul = np.full(n, -1, dtype=np.int64)
    m = vtree._units_left(uncm, n, ul)
    w = {key: np.full(n + 1, np.nan) for key in ("pib", "v", "vn", "r0", "r1", "pit", "pf")}
    xt, xbar, negv = np.full(C, np.nan), np.full(C, np.nan), np.full(C, np.nan)
    act, actj, sup, supj, newp, negp = (np.full(C, -7, dtype=np.int64) for _ in range(6))
    ins = np.zeros(C, dtype=np.int8)
    opn = np.arange(C, dtype=np.int64)
    pic, pos = arrays["pic"][:n + 1], arrays["pos"][:n + 1]
    s, steps, priced = vtree._volume(memp, clo, opn, 0, C, ul, m, n, kk, pi0, float(s0), float(target), int(T),
                                     w["pib"], xt, xbar, w["v"], w["vn"], w["r0"], w["r1"], w["pit"], act, actj,
                                     w["pf"], vtree.PRICING_KAPPA, sup, supj, ins, newp, negp, negv,
                                     arrays["cc"][:C], arrays["cm"][:C], arrays["cx"][:C], pic, pos, 1, None,
                                     *PAPER_RULES)
    left = ul[:m].copy()
    unit = {key: np.full(n, w[key][m]) for key in ("r1", "pit", "pf")}
    for key in unit:
        unit[key][left] = w[key][:m]
    return dict(pib=w["pib"][:n].copy(), **unit, xt=xt, xbar=xbar, sigma=s, steps=steps, priced=priced, ins=ins,
                left=left, dummy={"pib": float(w["pib"][n]), "pit": float(w["pit"][m]), "pf": float(w["pf"][m])})


# ----------------------------------------------------------------------------- edges


@pytest.mark.parametrize("n", [2, 3])
def test_an_arm_of_fewer_than_four_markets_steps_in_the_packed_layout(n):
    pool, root, k = _arm(5, n)
    assert pool.members.shape[1] == n, "an arm of n < 4 markets has groups of at most n members"
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    packed, general, _ = _check(mem, clo, n, kk, pi0, s0, np.inf, 40)
    assert packed["packed"] and packed["steps"] >= 0


def test_the_reference_refuses_a_packed_layout_past_65535_units():
    mem = np.array([[0, 1, 2]], dtype=np.int64)
    with pytest.raises(ValueError, match="65,535 units"):
        run_library(mem, np.array([1.0]), vtree.PACKED_MAX_UNITS + 1, 0, np.zeros(vtree.PACKED_MAX_UNITS + 1), 0.0,
                    np.inf, 5, packed=True)


def test_no_steps_prices_once_in_the_packed_layout():
    pool, root, k = _arm(3, 10)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    packed, _, _ = _check(mem, clo, n, kk, pi0, s0, np.inf, 0)
    assert packed["steps"] == 0 and packed["priced"] == mem.shape[0]
    assert np.array_equal(packed["pib"], pi0), "the multipliers are the ones handed in"


def test_a_target_met_by_the_first_pricing_takes_no_step_in_the_packed_layout():
    pool, root, k = _arm(3, 10)
    mem, clo, n, kk, pi0, s0 = _node(pool, root, k)
    packed, _, _ = _check(mem, clo, n, kk, pi0, s0, -1e9, 50)
    assert packed["steps"] == 0 and not packed["ins"].any()


def test_no_open_groups_in_the_packed_layout():
    mem, clo = np.zeros((0, 4), dtype=np.int64), np.zeros(0)
    packed, _, _ = _check(mem, clo, 6, 2, np.ones(6), 0.5, np.inf, 30)
    assert packed["priced"] == 0


def test_no_units_left_in_the_packed_layout():
    mem = np.array([[0, 1, -1, -1], [2, 3, -1, -1]], dtype=np.int64)
    packed, _, _ = _check(mem, np.array([1.0, 2.0]), 4, 0, np.zeros(4), 0.0, np.inf, 30, units=np.array([], int))
    assert packed["left"].size == 0 and np.all(packed["pib"] == 0.0)


def test_a_single_group_with_padding_and_no_cardinality_row_in_the_packed_layout():
    mem = np.array([[0, 1, 2, -1]], dtype=np.int64)
    packed, _, _ = _check(mem, np.array([3.0]), 3, 0, np.array([0.5, 1.5, 0.25]), 0.0, np.inf, 40)
    assert packed["dummy"]["pib"] == 0.0


def test_groups_of_two_three_and_four_members_together():
    rng = np.random.default_rng(8)
    n, C = 12, 90
    mem = -np.ones((C, 4), dtype=np.int64)
    for j in range(C):
        size = 2 + j % 3
        mem[j, :size] = rng.choice(n, size=size, replace=False)
    clo = rng.uniform(0.5, 3.0, size=C)
    _check(mem, clo, n, 3, rng.uniform(0.0, 1.0, size=n), 0.2, np.inf, 120)
