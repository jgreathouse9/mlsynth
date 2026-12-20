"""The volume tree's prune counts: what each rule cut, at each depth (:mod:`.vtree`, ``counts``).

Every rule the tree prunes by is a test on a node or a group, so each can be counted exactly. A node the tree places
is counted once, at its depth, under the first rule that settles it, in the order the tree tests them; the groups
are counted where a list is built and where a node is bounded. The tests hold the library's counts to a plain
Python replay of the tree that tallies the same rules (``count_tree`` of ``_vtree_reference.py``), and the stages
that run the tree (the proof, POPMUSIC and the certificate) to the sum of their trees' counts. The counts change
nothing the tree returns: the replay also checks the nodes, the work, the bound and the design.
"""
from __future__ import annotations

import dataclasses
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings, strategies as st

from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers import columns, popmusic, streamed, vtree
from mlsynth.utils.pangeo_helpers.structures import MipSolveReport, PruneCounts, TreeCounts

from _vtree_reference import COUNT_NAMES, count_tree

_ARMS = {}
_OUTCOMES = COUNT_NAMES[:9]
_PLACED = ("designs", "short_covers", "table", "budget", "empty", "listed", "ruled_out")


def _arm(seed, n, Q, min_pairs=1):
    """A random-walk arm of ``n`` units, its pool of groups of 2 to 2Q, its group count and root LP."""
    key = (seed, n, Q, min_pairs)
    if key not in _ARMS:
        rng = np.random.default_rng(seed)
        Y = rng.normal(size=(n, 12)).cumsum(axis=1) + rng.normal(size=(n, 1)) * 5.0
        pool = columns.score_columns(np.arange(n), Y, Q)
        k = columns.min_groups(n, Q, min_pairs)
        _ARMS[key] = (Y, pool, k, columns.root_lp(pool, k))
    return _ARMS[key]


def _named(res):
    """The search's counts by name, one entry a depth."""
    return {name: res.counts[:, c] for c, name in enumerate(vtree.COUNT_NAMES)}


def _nodes_counted(counts):
    return int(sum(counts[name].sum() for name in _OUTCOMES))


def _budget(root, on):
    return (root.reduced_costs, root.bound) if on else None


def _same_as_replay(pool, root, keep, k, best, table, budget, fix=True, node_limit=10**9, iterations=None):
    T = vtree.ITERATIONS if iterations is None else iterations
    res = vtree.search(pool, root, keep, k, best, node_limit, table_entries=None if table else 0,
                       budget=budget, fix=fix, iterations=T)
    stopped, up, design, nodes, work, ref = count_tree(pool, root, keep, k, best, T, fix, table=table,
                                                      budget=budget, node_limit=node_limit)
    assert (res.status == "node_limit") == stopped
    assert (res.nodes, res.work, res.upper) == (nodes, work, up)
    assert sorted(res.rows.tolist()) == sorted(np.asarray(keep)[design].tolist())   # the replay's are positions
    got = _named(res)
    for name in COUNT_NAMES:
        assert np.array_equal(got[name], ref[name]), name
    return res, ref


def _seed_design(pool, n):
    rows = np.array([columns.column_index(g, n) for g in columns.seed_partition(n)], dtype=np.int64)
    return rows, sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0))


class _Trees:
    """Records the result of every tree :func:`.vtree.search` runs, and the groups it was handed."""

    def __init__(self, monkeypatch):
        self.out, real = [], vtree.search

        def tree(pool, root, keep, *a, **kw):
            res = real(pool, root, keep, *a, **kw)
            self.out.append((res, int(np.asarray(keep).size)))
            return res
        monkeypatch.setattr(vtree, "search", tree)

    def tally(self):
        """The recorded trees' tally, built here and not by :func:`.vtree.tally` and :func:`.vtree.add_tally`, so a
        fault in those is not repeated in the reference: the searches that ran a tree, the groups each was handed,
        and their counts added depth by depth."""
        ran = [(res.counts, groups) for res, groups in self.out if getattr(res, "counts", None) is not None]
        if not ran:
            return None
        counts = np.zeros((max(c.shape[0] for c, _ in ran), len(COUNT_NAMES)), dtype=np.int64)
        for c, _ in ran:
            counts[:c.shape[0]] += c
        return vtree.Tally(len(ran), sum(g for _, g in ran), counts)


def _same_tally(a, b):
    assert (a is None) == (b is None)
    if a is not None:
        assert (a.trees, a.groups) == (b.trees, b.groups)
        assert np.array_equal(a.counts, b.counts)


# --- smoke ----------------------------------------------------------------------------------------------------------

def test_smoke_a_search_counts_each_rule_at_each_depth():
    """Smoke: a whole tree on a 12-unit Q = 2 arm reports one integer count a rule and a depth, none negative."""
    _, pool, k, root = _arm(2, 12, 2)
    res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8)
    assert res.counts.dtype == np.int64 and res.counts.shape == (12 // 2 + 3, len(vtree.COUNT_NAMES))
    assert (res.counts >= 0).all() and res.counts.sum() > 0


def test_smoke_an_exact_solve_reports_each_stages_counts(monkeypatch):
    """Smoke: an exact solve whose proof is capped runs the proof, POPMUSIC and the certificate, and the report
    carries a :class:`TreeCounts` for each stage that ran a tree."""
    Y, _, _, _ = _arm(2, 14, 3)
    monkeypatch.setattr(columns.cover, "VOLUME_NODE_LIMIT", 1)
    _, d = columns.solve_exact(np.arange(14), Y, 3)
    report = MipSolveReport.from_diagnostics(d)
    assert isinstance(report.prune_counts, PruneCounts)
    assert isinstance(report.prune_counts.proof, TreeCounts) and isinstance(report.prune_counts.certify, TreeCounts)
    assert report.prune_counts.proof.trees >= 1 and report.prune_counts.certify.placed == d["certify_nodes"]


# --- unit: the tree against its replay ------------------------------------------------------------------------------

@pytest.mark.parametrize("seed,n,Q,min_pairs,table,budget", [
    (2, 12, 2, 1, True, False), (3, 11, 3, 1, True, True), (8, 14, 2, 3, False, True), (13, 70, 1, 1, True, True),
    (5, 16, 2, 1, True, True), (9, 13, 2, 1, False, False)])
def test_the_counts_are_the_replays_tally(seed, n, Q, min_pairs, table, budget):
    """One mask word below 65 units, where the child's list is built without a branch, and two at 70; with the
    table and the path budget on and off."""
    _, pool, root_k, root = _arm(seed, n, Q, min_pairs)
    _, ref = _same_as_replay(pool, root, np.arange(len(pool)), root_k, np.inf, table, _budget(root, budget))
    assert _nodes_counted(ref) > 1


def test_past_two_mask_words_the_counts_are_the_replays_tally():
    """At 130 units a group's mask takes three words, and the child's list is built by the general loop, which
    tests the path budget before the unit clash."""
    _, pool, k, root = _arm(1, 130, 1)
    first = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**6)
    z = first.upper * 1.002
    keep = np.flatnonzero(np.asarray(root.reduced_costs) <= z - root.bound)
    res, ref = _same_as_replay(pool, root, keep, k, z, True, _budget(root, True))
    assert ref["ruled_out"].sum() > 0 and ref["table"].sum() > 0 and res.status == "proved"


def test_each_node_is_counted_once():
    """Every node the tree places, and its root, is settled by exactly one rule."""
    _, pool, k, root = _arm(13, 70, 1)
    res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8, budget=_budget(root, True))
    assert _nodes_counted(_named(res)) == res.nodes + 1


def test_a_rule_that_is_off_counts_nothing():
    _, pool, k, root = _arm(5, 16, 2)
    keep = np.arange(len(pool))
    on = _named(vtree.search(pool, root, keep, k, np.inf, 10**8, budget=_budget(root, True)))
    assert on["budget"].sum() > 0 and on["ruled_out"].sum() > 0
    no_table = _named(vtree.search(pool, root, keep, k, np.inf, 10**8, table_entries=0))
    no_budget = _named(vtree.search(pool, root, keep, k, np.inf, 10**8))
    no_fix = _named(vtree.search(pool, root, keep, k, np.inf, 10**8, fix=False))
    no_steps = _named(vtree.search(pool, root, keep, k, np.inf, 10**8, iterations=0))
    assert no_table["table"].sum() == 0
    assert no_budget["budget"].sum() == 0 and no_budget["ruled_out"].sum() == 0
    assert no_fix["fixed"].sum() == 0 and no_steps["after_steps"].sum() == 0


def test_with_the_table_on_it_cuts_nodes():
    _, pool, k, root = _arm(2, 12, 2)
    assert _named(vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8))["table"].sum() > 0


def test_fixing_and_volume_steps_are_counted_where_they_act():
    _, pool, k, root = _arm(2, 12, 2)
    got = _named(vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8))
    assert got["fixed"].sum() > 0 and got["after_steps"].sum() > 0 and got["at_parent"].sum() > 0


def test_no_group_places_the_root():
    """The root is bounded, not placed: no placement count at depth 0, and every group handed in is open there."""
    _, pool, k, root = _arm(13, 70, 1)
    keep = np.arange(len(pool))[::2]
    got = _named(vtree.search(pool, root, keep, k, np.inf, 10**5, budget=_budget(root, True)))
    assert all(got[name][0] == 0 for name in _PLACED)
    assert got["open"][0] == keep.size and sum(got[name][0] for name in _OUTCOMES) == 1


def test_each_branched_node_places_its_children():
    """In a tree that ends, a node that branches places at least one child at the next depth, and no node is placed
    below a depth where none branched."""
    _, pool, k, root = _arm(13, 70, 1)
    res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**8, budget=_budget(root, True))
    got = _named(res)
    below = sum(got[name][1:] for name in _OUTCOMES)
    assert res.status == "proved"
    assert (below >= got["branched"][:-1]).all() and (below[got["branched"][:-1] == 0] == 0).all()


def test_the_count_names_are_the_columns_in_order():
    assert vtree.COUNT_NAMES == COUNT_NAMES and len(set(vtree.COUNT_NAMES)) == len(vtree.COUNT_NAMES)
    assert vtree.COUNT_NAMES[:vtree.OUTCOMES] == _OUTCOMES


# --- unit: the round schedule ---------------------------------------------------------------------------------------

def _small_rounds(monkeypatch, tasks=2, cap=5):
    monkeypatch.setattr(vtree, "ROUND_TASKS", tasks)
    monkeypatch.setattr(vtree, "ROUND_CAP", cap)


@pytest.mark.parametrize("tasks,cap", [(2, 5), (3, 4), (1, 7)])
def test_rounds_count_each_node_once_on_every_thread_count(monkeypatch, tasks, cap):
    """A task replays its path's nodes, which an earlier task placed and bounded; they are not counted again. So
    each node is settled once over the rounds, and the counts are the same for every thread count."""
    _small_rounds(monkeypatch, tasks, cap)
    _, pool, k, root = _arm(5, 16, 2)
    keep = np.arange(len(pool))
    outs = [vtree.search(pool, root, keep, k, np.inf, 10**8, threads=t, budget=_budget(root, True))
            for t in (1, 2, 3)]
    for res in outs:
        assert _nodes_counted(_named(res)) == res.nodes + 1
        assert np.array_equal(res.counts, outs[0].counts)


def _below_the_optimum(pool, root, k, keep):
    """An incumbent just under the optimum's upper bound: the tree accepts no design, so its cutoff never moves."""
    opt = vtree.search(pool, root, keep, k, np.inf, 10**8, table_entries=0)
    return float(opt.upper) * (1.0 - 1e-6) if opt.rows.size else None


@pytest.mark.parametrize("arm,tasks,cap", [((5, 16, 2), 2, 5), ((2, 14, 3), 2, 5), ((3, 18, 2), 2, 6)])
def test_rounds_count_what_the_serial_tree_counts_when_the_order_cannot_matter(monkeypatch, arm, tasks, cap):
    """With an incumbent under the optimum (no design is accepted, so the cutoff is fixed) and the covered-set table
    off, the nodes the tree settles do not depend on the order it visits them in. The rounds, whose tasks replay
    their paths' nodes, then count exactly what the serial tree counts, in every column: a replayed node, list scan
    or open group counted again shows here, though it is the same on every thread count."""
    _small_rounds(monkeypatch, tasks, cap)
    _, pool, k, root = _arm(*arm)
    keep = np.arange(len(pool))
    best = _below_the_optimum(pool, root, k, keep)
    serial = vtree.search(pool, root, keep, k, best, 10**8, table_entries=0, budget=_budget(root, True))
    for t in (1, 2):
        rounds = vtree.search(pool, root, keep, k, best, 10**8, table_entries=0, threads=t,
                              budget=_budget(root, True))
        assert rounds.nodes == serial.nodes
        assert np.array_equal(rounds.counts, serial.counts)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 30), n=st.integers(6, 14), Q=st.sampled_from([1, 2, 3]), tasks=st.integers(1, 3),
       cap=st.integers(2, 7), budget=st.booleans())
def test_property_the_rounds_count_what_the_serial_tree_counts(seed, n, Q, tasks, cap, budget):
    """Over arms, round schedules and the path budget on and off, under an incumbent the tree cannot improve and
    with the table off: the rounds settle the serial tree's nodes and count them as it does."""
    assume(not (Q == 1 and n % 2))                # pairs alone cannot cover an odd arm
    _, pool, k, root = _arm(seed, n, Q)
    keep = np.arange(len(pool))
    best = _below_the_optimum(pool, root, k, keep)
    assume(best is not None)
    serial = vtree.search(pool, root, keep, k, best, 10**8, table_entries=0, budget=_budget(root, budget))
    saved = vtree.ROUND_TASKS, vtree.ROUND_CAP
    vtree.ROUND_TASKS, vtree.ROUND_CAP = tasks, cap
    try:
        rounds = vtree.search(pool, root, keep, k, best, 10**8, table_entries=0, threads=2,
                              budget=_budget(root, budget))
    finally:
        vtree.ROUND_TASKS, vtree.ROUND_CAP = saved
    assert rounds.nodes == serial.nodes
    assert np.array_equal(rounds.counts, serial.counts)


def test_a_task_counts_the_node_at_its_paths_end_only_when_it_chooses_its_candidates():
    """A task handed a path and no candidates tries every candidate at the path's end, so that node is its own; a
    task handed candidates there replays a node an earlier task bounded."""
    _, pool, k, root = _arm(2, 12, 2)
    keep = np.arange(len(pool))
    whole = vtree.search(pool, root, keep, k, np.inf, 10**8, table_entries=0)
    mem = np.ascontiguousarray(pool.members[keep], dtype=np.int64)
    n = int(pool.unit_indices.size)
    path = np.asarray([int(whole.rows[0])], dtype=np.int64)

    def run(allow):
        return vtree._tree(mem, vtree._group_masks(mem, vtree._words(n)), np.ascontiguousarray(pool.cost_lo),
                           np.ascontiguousarray(pool.cost_up), n, int(k), np.ascontiguousarray(root.pi, dtype=float),
                           float(max(root.sigma, 0.0)), np.inf, vtree.ITERATIONS, True, 10**8,
                           vtree.cover.new_progress(), 1 << 30, float(vtree.PRICING_KAPPA), 0.0, 0.0, 0,
                           int(vtree.TABLE_START), vtree._WORK_NONE, path, allow, *vtree._step_rules(), False,
                           vtree._NO_RC, 0.0, *vtree._layout(mem.shape[1], n))
    own, replay = run(np.zeros(0, dtype=np.int64)), run(np.asarray([0], dtype=np.int64))
    counted = lambda out: int(out[11][:, :vtree.OUTCOMES].sum())  # noqa: E731
    assert counted(own) == own[3] + 1 and counted(replay) == replay[3]


@pytest.mark.parametrize("seed,n,Q,min_pairs,budget,node_limit", [
    (2, 12, 2, 1, True, 10**8), (6, 6, 2, 3, False, 10**8), (13, 70, 1, 1, True, 400), (1, 130, 1, 1, True, 60)])
def test_the_trees_python_body_counts_as_the_compiled_tree(monkeypatch, seed, n, Q, min_pairs, budget, node_limit):
    """The compiled tree and its Python body (``_tree.py_func``) count alike, in one, two and three mask words and
    on an arm with short covers: the counters are plain integer additions with no compiled-only path."""
    _, pool, k, root = _arm(seed, n, Q, min_pairs)
    keep = np.arange(len(pool))
    args = (pool, root, keep, k, np.inf, node_limit)
    compiled = vtree.search(*args, budget=_budget(root, budget))
    monkeypatch.setattr(vtree, "_tree", vtree._tree.py_func)
    body = vtree.search(*args, budget=_budget(root, budget))
    assert (body.nodes, body.work, body.upper) == (compiled.nodes, compiled.work, compiled.upper)
    assert np.array_equal(body.counts, compiled.counts) and _nodes_counted(_named(body)) == body.nodes + 1


# --- unit: the stages -----------------------------------------------------------------------------------------------

def test_a_tally_sums_trees_of_any_depth():
    a = vtree.Tally(1, 10, np.ones((3, len(vtree.COUNT_NAMES)), dtype=np.int64))
    b = vtree.Tally(2, 5, np.full((5, len(vtree.COUNT_NAMES)), 2, dtype=np.int64))
    s = vtree.add_tally(a, b)
    assert (s.trees, s.groups) == (3, 15) and s.counts.shape == (5, len(vtree.COUNT_NAMES))
    assert (s.counts[:3] == 3).all() and (s.counts[3:] == 2).all()
    assert vtree.add_tally(None, a) is a and vtree.add_tally(a, None) is a and vtree.add_tally(None, None) is None


def _cheap_pairs(seed, n, Q):
    """An arm whose groups of four cost more than their pairs (``_cheap_pairs`` of test_pangeo_count_split.py): the
    optimum is all pairs, a design of more than k groups, which only the count split's tail can hold."""
    _, pool, k, _ = _arm(seed, n, Q)
    sz = (pool.members >= 0).sum(axis=1)
    pool = dataclasses.replace(pool, **{f: np.where(sz == 2, getattr(pool, f) * 1e-3, getattr(pool, f) + 10.0)
                                        for f in ("cost", "cost_lo", "cost_up")})
    return pool, k, columns.root_lp(pool, k)


@pytest.mark.parametrize("arm, split, sides", [
    ((7, 24, 2), False, ("off", None)),
    ((7, 24, 2), True, ("both", "lp")),          # FREE of test_pangeo_count_split.py: the k side's tree
    ((5, 12, 2), True, ("both", "searched")),    # all pairs: the k side holds no group, the tail's tree
])
def test_the_proof_reports_the_sum_of_its_trees(monkeypatch, arm, split, sides):
    """The proof's counts are those of every tree it ran, each with the groups it searched: the unsplit tree, and
    with the count split its k side's and its tail's, on an arm where each side is the one that builds a tree."""
    seed, n, Q = arm
    if sides[1] == "searched":
        pool, k, root = _cheap_pairs(seed, n, Q)
    else:
        _, pool, k, root = _arm(seed, n, Q)
    start = columns.cover.start_design(pool, root, k, Q)
    rows = np.asarray(start.rows, dtype=np.int64)
    z_up = sum((Fraction(float(pool.cost_up[j])) for j in rows), Fraction(0))
    trees = _Trees(monkeypatch)
    found = columns._search_from(pool, root, k, Q, 10**8, z_up, rows, count_split=split)
    assert (found["count_split"], found.get("count_split_tail")) == sides
    assert found["counts"] is not None and found["counts"].trees >= 1
    _same_tally(found["counts"], trees.tally())


def _stages_hold_every_tree(d, trees, names):
    """The solve filed exactly ``names``, their tallies add up to every tree it ran, and each POPMUSIC and
    certificate stage placed the nodes it reported."""
    stages = d["prune_counts"]
    assert set(stages) == set(names)
    total = None
    for tally in stages.values():
        total = vtree.add_tally(total, tally)
    _same_tally(total, trees.tally())
    report = MipSolveReport.from_diagnostics(d).prune_counts
    for name, key in (("start_popmusic", "start_popmusic_nodes"), ("popmusic", "popmusic_nodes"),
                      ("certify", "certify_nodes")):
        if name in names:
            assert getattr(report, name).placed == d[key] > 0


def test_solve_exact_reports_each_stage_by_name(monkeypatch):
    """Each stage's counts go under its name, and they hold every tree the solve ran. POPMUSIC's clusters of four
    markets grown by two run trees on a 14-market arm; a proof capped at one node is certified."""
    Y, _, _, _ = _arm(2, 14, 3)
    monkeypatch.setattr(popmusic, "ALPHA", 4)
    monkeypatch.setattr(popmusic, "DELTA", 2)
    trees = _Trees(monkeypatch)
    _, d = columns.solve_exact(np.arange(14), Y, 3, search_node_limit=1, popmusic_node_limit=10**6)
    _stages_hold_every_tree(d, trees, ("start_popmusic", "proof", "certify"))


def test_popmusic_on_a_capped_proofs_design_is_filed_apart_from_popmusic_on_its_start(monkeypatch):
    """A proof stopped at its cap holding a design other than the one POPMUSIC returned on its start sends that
    design to POPMUSIC again: those trees are filed under ``popmusic``, the first ones under ``start_popmusic``.
    The proof is replaced by one that holds the seed design and ran no tree, so it files nothing."""
    n, Q = 14, 3
    Y, pool, k, root = _arm(2, n, Q)
    monkeypatch.setattr(popmusic, "ALPHA", 4)
    monkeypatch.setattr(popmusic, "DELTA", 2)
    seed_rows = _seed_design(pool, n)[0]
    monkeypatch.setattr(columns, "_search_from", lambda *a, **kw: dict(
        search="node_limit", rows=np.asarray(seed_rows, np.int64), lower=0.0, nodes=0, work=0, kept=0,
        stage="volume", seconds=0.0, counts=None))
    trees = _Trees(monkeypatch)
    _, d = columns.solve_exact(np.arange(n), Y, Q, search_node_limit=1, popmusic_node_limit=10**6)
    _stages_hold_every_tree(d, trees, ("start_popmusic", "popmusic", "certify"))


def test_the_proof_from_the_first_mips_design_is_filed_as_the_proof(monkeypatch):
    """When the quick search stops at its cap with no design, the proof runs from the first MIP's design (the
    setting of test_pangeo_cover.py's proof after the first MIP); its trees are the proof's."""
    monkeypatch.setattr(columns.cover, "WINDOW_NODE_LIMIT", 0)
    monkeypatch.setattr(columns.cover, "START_NODE_LIMIT", 0)
    monkeypatch.setattr(columns.cover, "SEARCH_QUICK_LIMIT", 1)
    monkeypatch.setattr(columns, "FIRST_PER_UNIT", 0)
    monkeypatch.setattr(columns, "FIRST_MIN", 1)
    Y, _, _, _ = _arm(22, 14, 3)
    trees = _Trees(monkeypatch)
    _, d = columns.solve_exact(np.arange(14), Y, 3, popmusic_node_limit=0)
    assert d["search_start"] == "first_mip"
    _stages_hold_every_tree(d, trees, ("proof",))


def test_solve_streamed_reports_each_stage_by_name(monkeypatch):
    n, Q = 10, 2
    Y, pool, _, _ = _arm(7, n, Q)
    rows, _ = _seed_design(pool, n)
    trees = _Trees(monkeypatch)
    _, d = streamed.solve_streamed(np.arange(n), Y, Q, start=pool.candidates(rows), max_columns=10**6,
                                   search_node_limit=1)
    stages = d["prune_counts"]
    # at 10 units POPMUSIC's first cluster holds the arm, so it runs no tree and files no counts
    assert {"proof", "certify"} <= set(stages) <= {"proof", "popmusic", "certify"}
    assert ("popmusic" in stages) == (d["popmusic_subproblems"] > 0)
    total = None
    for tally in stages.values():
        total = vtree.add_tally(total, tally)
    _same_tally(total, trees.tally())
    assert MipSolveReport.from_diagnostics(d).prune_counts.certify.placed == d["certify_nodes"]


def test_the_streamed_popmusic_is_filed_by_name(monkeypatch):
    """POPMUSIC after a capped streamed proof, with clusters of four markets grown by two so it runs trees on a
    ten-market arm, files its trees under ``popmusic``; with the proof's and the certificate's, they are every tree
    the solve ran."""
    n, Q = 10, 2
    Y, pool, _, _ = _arm(7, n, Q)
    rows, _ = _seed_design(pool, n)
    monkeypatch.setattr(popmusic, "ALPHA", 4)
    monkeypatch.setattr(popmusic, "DELTA", 2)
    trees = _Trees(monkeypatch)
    _, d = streamed.solve_streamed(np.arange(n), Y, Q, start=pool.candidates(rows), max_columns=10**6,
                                   search_node_limit=1, popmusic_node_limit=10**6)
    _stages_hold_every_tree(d, trees, ("proof", "popmusic", "certify"))


# --- unit: the report -----------------------------------------------------------------------------------------------

def test_a_stages_report_reads_its_counts_by_name():
    counts = np.zeros((6, len(vtree.COUNT_NAMES)), dtype=np.int64)
    col = {name: c for c, name in enumerate(vtree.COUNT_NAMES)}
    counts[0, col["branched"]] = 1
    counts[0, col["open"]] = 40
    counts[0, col["fixed"]] = 10
    counts[1, col["budget"]] = 3
    counts[1, col["at_parent"]] = 1
    counts[1, col["listed"]] = 30
    counts[1, col["ruled_out"]] = 6
    tc = TreeCounts.from_tally(vtree.Tally(1, 40, counts))
    assert (tc.trees, tc.groups, tc.placed) == (1, 40, 4)
    assert tc.budget == (0, 3) and tc.branched == (1, 0) and tc.open == (40, 0)
    assert tc.totals()["budget"] == 3 and tc.totals()["listed"] == 30
    shares = tc.shares()
    assert shares["budget"] == 3 / 5 and shares["at_parent"] == 1 / 5 and shares["branched"] == 1 / 5
    assert shares["ruled_out"] == 6 / 30 and shares["fixed"] == 10 / 40


def test_the_report_keeps_the_depths_up_to_the_deepest_count():
    counts = np.zeros((9, len(vtree.COUNT_NAMES)), dtype=np.int64)
    counts[0, vtree.COUNT_NAMES.index("branched")] = 1
    counts[3, vtree.COUNT_NAMES.index("designs")] = 2
    tc = TreeCounts.from_tally(vtree.Tally(1, 7, counts))
    assert all(len(getattr(tc, name)) == 4 for name in vtree.COUNT_NAMES)


def test_the_report_has_no_counts_when_no_tree_ran():
    d = dict(backend="highs", solver_name=None, status="optimal", presolve_retry=False, mip_rel_gap_requested=0.0,
             mip_abs_gap_requested=0.0, gap_enforced=True, objective_value=1.0, solve_seconds=0.1)
    assert MipSolveReport.from_diagnostics(d).prune_counts is None
    assert PruneCounts.from_stages({}) is None


# --- edge -----------------------------------------------------------------------------------------------------------

def test_no_group_runs_no_tree_and_counts_nothing():
    _, pool, k, root = _arm(2, 12, 2)
    res = vtree.search(pool, root, np.zeros(0, dtype=np.int64), k, 5.0, 10**6)
    assert res.counts is None and vtree.tally(res, 0) is None


def test_a_root_its_bound_prunes_is_the_only_count():
    """Below the root's bound the root is pruned at the multipliers it starts from, before any step."""
    _, pool, k, root = _arm(2, 12, 2)
    res = vtree.search(pool, root, np.arange(len(pool)), k, float(root.bound) - 1.0, 10**6)
    got = _named(res)
    assert res.nodes == 0 and got["at_parent"][0] == 1 and _nodes_counted(got) == 1


def test_a_zero_node_limit_counts_the_root_alone():
    _, pool, k, root = _arm(2, 12, 2)
    res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 0)
    got = _named(res)
    assert res.status == "node_limit" and got["branched"][0] == 1 and _nodes_counted(got) == 1


def test_a_two_unit_arm_places_one_design():
    _, pool, k, root = _arm(4, 2, 1)
    res = vtree.search(pool, root, np.arange(len(pool)), k, np.inf, 10**6)
    got = _named(res)
    assert got["branched"][0] == 1 and got["designs"][1] == 1 and _nodes_counted(got) == 2


def test_a_cover_with_too_few_groups_is_counted_apart_from_a_design():
    """With at least three pairs asked of six units, a cover by one group of four and one pair is too short."""
    _, pool, k, root = _arm(6, 6, 2, min_pairs=3)
    res, ref = _same_as_replay(pool, root, np.arange(len(pool)), k, np.inf, False, None)
    assert k == 3 and ref["short_covers"].sum() > 0 and ref["designs"].sum() > 0


# --- failure --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("trees,groups,counts,match", [
    (1, 5, np.zeros((3, 4), dtype=np.int64), "columns"),
    (1, 5, np.zeros((3, 13)), "integer"),
    (1, 5, -np.ones((3, 13), dtype=np.int64), "negative"),
    (-1, 5, np.zeros((3, 13), dtype=np.int64), "trees"),
    (1, -2, np.zeros((3, 13), dtype=np.int64), "groups"),
    (1, 5, np.zeros(13, dtype=np.int64), "columns"),
])
def test_a_malformed_tally_is_refused(trees, groups, counts, match):
    with pytest.raises(MlsynthConfigError, match=match):
        TreeCounts.from_tally(vtree.Tally(trees, groups, counts))


def test_a_stage_of_another_name_is_refused():
    tally = vtree.Tally(1, 5, np.zeros((3, len(vtree.COUNT_NAMES)), dtype=np.int64))
    with pytest.raises(MlsynthConfigError, match="window"):
        PruneCounts.from_stages({"window": tally})


# --- properties -----------------------------------------------------------------------------------------------------

@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 30), n=st.integers(5, 13), Q=st.sampled_from([1, 2, 3]), table=st.booleans(),
       budget=st.booleans(), fix=st.booleans(), slack=st.sampled_from([None, 0.0, 0.02, 0.3]),
       node_limit=st.sampled_from([0, 3, 40, 10**9]), iterations=st.sampled_from([0, 5, None]))
def test_property_the_counts_are_the_replays_tally_and_each_node_is_counted_once(seed, n, Q, table, budget, fix,
                                                                                 slack, node_limit, iterations):
    assume(not (Q == 1 and n % 2))                # pairs alone cannot cover an odd arm
    _, pool, k, root = _arm(seed, n, Q)
    keep, best = np.arange(len(pool)), np.inf
    if slack is not None:
        opt = vtree.search(pool, root, keep, k, np.inf, 10**9)
        best = float(opt.upper) * (1.0 + slack) + 1e-9 * abs(float(opt.upper))
        keep = np.flatnonzero(np.asarray(root.reduced_costs) <= best - root.bound)
    if keep.size == 0:
        return
    res, ref = _same_as_replay(pool, root, keep, k, best, table, _budget(root, budget), fix=fix,
                               node_limit=node_limit, iterations=iterations)
    assert _nodes_counted(ref) == res.nodes + 1 and (res.counts >= 0).all()
    assert res.counts[0, vtree.COUNT_NAMES.index("open")] == keep.size
