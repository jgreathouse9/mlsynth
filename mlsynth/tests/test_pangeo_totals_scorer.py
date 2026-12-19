"""The totals objective's scorer (``objective="supergeo_total"``): each group's splits read in one pass, and the
bounds formed once a group, the same results bit for bit as the per-split arithmetic.

The reference below is that arithmetic written out in Python, operation for operation: for every admitted split in
:func:`columns._split_masks`'s order, the difference of the halves' totals ``d`` summed position by position, its
square, the group's rounding bound ``e``, and the split's lower and upper bounds; the cheapest split wins, a tie to
the first, and the lower bound is the least over the splits. Python's floats and numpy's float64 are IEEE doubles and
numba does not contract a multiply and an add, so each value it forms is the value the compiled scorer must return.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth.utils.pangeo_helpers import columns as col


def _reference(Y, Q, borders=None, gap=None):
    """(members, cost, cost_lo, cost_up, side_a) of the totals pool by the per-split arithmetic."""
    n, T = Y.shape
    idx = np.arange(n)
    width = max(min(2 * Q, n), 1)
    k = col._prepare(np.asarray(Y, float), "supergeo_total", None, None, None, None, width)
    tot, tot_err, gam = k["tot"], k["tot_err"], k["gam"]
    apart, sep = col._borders_by_position(borders, idx, n)
    spend, tau = col._spend_gap_by_position(gap, idx, n)
    pool = col.score_columns(idx, Y, Q, "supergeo_total", borders=borders, spend_gap=gap)
    members = pool.members
    U, ETA = col._U, col._ETA
    cost = np.empty(len(members))
    lo_out = np.empty(len(members))
    up_out = np.empty(len(members))
    side = np.zeros(len(members), np.int64)
    for r, row in enumerate(members):
        gs = np.ascontiguousarray(row[row >= 0], dtype=np.int64)
        m = gs.size
        best = best_lo = best_up = np.inf
        best_mask = 0
        seen = False
        for mask in col._split_masks(m, Q):
            ok = True
            if sep:
                for p in range(m):
                    if (mask >> p) & 1:
                        for q in range(m):
                            if not (mask >> q) & 1 and apart[gs[p], gs[q]]:
                                ok = False
            if ok and tau >= 0.0:
                ok = bool(col._split_gap_ok(spend, gs, m, mask, tau, 4.0 * gam[m + 2]))
            if not ok:
                continue
            seen = True
            d = a = e = 0.0
            for p in range(m):
                if (mask >> p) & 1:
                    d += tot[gs[p]]
                else:
                    d -= tot[gs[p]]
                a += abs(tot[gs[p]])
                e += tot_err[gs[p]]
            e = (e + gam[m + 1] * a) * (1.0 + 4.0 * U)
            s = d * d
            ad = abs(d)
            lo = max(((ad - e) * (ad - e) - ETA) * (1.0 - 4.0 * U) - ETA, 0.0) if ad > e else 0.0
            up = ((ad + e) * (ad + e) + ETA) * (1.0 + 4.0 * U) + ETA
            if lo < best_lo:
                best_lo = lo
            if s < best:
                best = s
                best_up = up
                best_mask = mask
        if not seen:
            best = best_lo = best_up = col._UNSPLIT
        cost[r], lo_out[r], up_out[r], side[r] = best, best_lo, best_up, best_mask
    if sep or tau >= 0.0:
        blocked = cost == col._UNSPLIT
        split = side != 0
        M = col.blocked_cost(n, float(up_out[split].max()) if split.any() else 0.0)
        cost[blocked] = lo_out[blocked] = up_out[blocked] = M
        side = col._split_shape(members, side, int(Q))
    return pool, (members, cost, lo_out, up_out, side)


def _assert_identical(pool, ref):
    members, cost, lo, up, side = ref
    assert np.array_equal(pool.members, members)
    for name, got, want in (("cost", pool.cost, cost), ("cost_lo", pool.cost_lo, lo), ("cost_up", pool.cost_up, up)):
        assert got.dtype == want.dtype and np.array_equal(got.view(np.int64), want.view(np.int64)), name
    assert np.array_equal(pool.side_a, side), "side_a"


def _panel(kind, rng, n, T):
    if kind == "normal":
        return rng.normal(size=(n, T))
    if kind == "ties":                           # small integers: many splits cost the same
        return rng.integers(-3, 4, size=(n, T)).astype(float)
    if kind == "level":                          # a large shared level, small differences
        return 1e7 + rng.normal(size=(n, T)) * 1e-2
    if kind == "equal":                          # every market the same: every split ties at 0
        return np.ones((n, T))
    return rng.integers(0, 2, size=(n, T)).astype(float) * 10.0 ** float(rng.integers(-3, 4))


KINDS = ("normal", "ties", "level", "equal", "sparse")


class TestBitIdentity:
    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("Q", [1, 2, 3])
    def test_the_pool_is_the_per_split_arithmetic(self, kind, Q):
        rng = np.random.default_rng(7)
        Y = _panel(kind, rng, 8, 4)
        _assert_identical(*_reference(Y, Q))

    @given(seed=st.integers(0, 2**32 - 1), n=st.integers(2, 9), T=st.integers(1, 5), Q=st.integers(1, 4),
           kind=st.sampled_from(KINDS), borders=st.booleans(), gap=st.booleans(),
           tau=st.floats(0.0, 0.95, allow_nan=False))
    @settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_property_the_pool_is_the_per_split_arithmetic(self, seed, n, T, Q, kind, borders, gap, tau):
        rng = np.random.default_rng(seed)
        Y = _panel(kind, rng, n, T)
        B = None
        if borders:
            B = rng.random((n, n)) < 0.3
            B = B | B.T
            np.fill_diagonal(B, False)
        G = None
        if gap:
            sp = rng.random(n)
            G = (sp / sp.sum(), tau)
        _assert_identical(*_reference(Y, Q, borders=B, gap=G))

    def test_a_tie_goes_to_the_first_split(self):
        # Four equal markets: all three 2 v 2 splits of the group cost 0, and the first in the tables' order wins.
        pool, ref = _reference(np.ones((4, 3)), 2)
        _assert_identical(pool, ref)
        row = [r for r, g in enumerate(pool.members) if (g >= 0).sum() == 4][0]
        assert pool.cost[row] == 0.0
        assert pool.side_a[row] == col._split_masks(4, 2)[0]

    def test_the_lower_bound_is_the_least_over_the_splits_not_the_chosen_ones(self):
        # Squaring is strictly increasing on normal doubles, so the chosen split has the least |d| unless the squares
        # fall below the normal range. Here markets 0 and 2 differ by a few units in the last place near 2**-520:
        # splits {0} v {1, 2} and {0, 1} v {2} have |d| within 1e-172 of each other, their squares (about 1e-314,
        # subnormal) round to one double, the first is chosen, and the second's lower bound is one step below its.
        Y = np.array([[5.4569650970954816e-157], [2.294668112026216e-157], [5.456965097095486e-157]])
        pool, ref = _reference(Y, 2)
        _assert_identical(pool, ref)
        row = [r for r, g in enumerate(pool.members) if (g >= 0).sum() == 3][0]
        k = col._prepare(Y, "supergeo_total", None, None, None, None, 3)
        e = (k["tot_err"].sum() + k["gam"][4] * np.abs(k["tot"]).sum()) * (1.0 + 4.0 * col._U)
        ad = abs(k["tot"][0] - k["tot"][1] - k["tot"][2])         # the chosen split's |d|, {0} v {1, 2}
        chosen_lo = max(((ad - e) * (ad - e) - col._ETA) * (1.0 - 4.0 * col._U) - col._ETA, 0.0)
        assert pool.side_a[row] == 1
        assert pool.cost_lo[row] < chosen_lo

    def test_the_upper_bound_is_the_chosen_splits_not_the_least_ones(self):
        # Four markets within a few thousand units in the last place of 2**-492: the 2 v 2 splits have |d| near
        # 1.4e-162, two of them square to one subnormal double, and the first (chosen) has the larger |d|. With the
        # group's rounding bound e added, (|d| + e)**2 separates them, so the upper bound at the least |d| is one
        # step below the chosen split's and would not bracket the chosen split's cost.
        Y = np.array([[7.820637090568374e-149], [7.82063709056179e-149], [7.820637090561787e-149],
                      [7.820637090568235e-149]])
        pool, ref = _reference(Y, 2)
        _assert_identical(pool, ref)
        row = [r for r, g in enumerate(pool.members) if (g >= 0).sum() == 4][0]
        k = col._prepare(Y, "supergeo_total", None, None, None, None, 4)
        tot = k["tot"]
        e = (k["tot_err"].sum() + k["gam"][5] * np.abs(tot).sum()) * (1.0 + 4.0 * col._U)
        least = np.inf
        for mask in col._split_masks(4, 2):
            d = 0.0
            for p in range(4):
                d = d + tot[p] if (mask >> p) & 1 else d - tot[p]
            least = min(least, abs(d))
        up_at_least = ((least + e) * (least + e) + col._ETA) * (1.0 + 4.0 * col._U) + col._ETA
        assert pool.cost_up[row] > up_at_least


class TestTheTotalsData:
    """The totals pass reaches the batch scorer as its own argument, ``None`` except for the totals objective without
    covariates, as the split-skipping data do, so the scorer compiled for every other case compiles no totals pass.
    The general per-split scorer is dropped by its own key (:class:`TestWhatCompiles`)."""

    @pytest.mark.parametrize("obj, has_cov, expect", [
        (3, False, True),
        (3, True, False),        # covariates: the per-split loop adds the covariate term
        (0, False, False),
        (1, False, False),
        (2, False, False),
    ])
    def test_the_data_exist_only_for_the_totals_without_covariates(self, obj, has_cov, expect):
        tot, err = np.arange(3.0), np.ones(3)
        tk = col._totals_data(tot, err, obj, has_cov)
        assert (tk is not None) == expect
        if expect:
            assert tk[0] is tot and tk[1] is err

    def test_the_kernels_take_them_after_the_skip_data(self):
        import inspect
        for f in (col._score_stored, col._score_pass):
            ps = list(inspect.signature(f.py_func).parameters)
            assert ps.index("tk") == ps.index("sk") + 1, f.__name__

    def test_the_general_batch_scorer_does_not_take_them(self):
        # the totals pass has its own batch function: the general one never reads the totals data
        import inspect
        assert "tk" not in inspect.signature(col._score_batch.py_func).parameters
        assert "tk" in inspect.signature(col._score_totals_batch.py_func).parameters

    @pytest.mark.parametrize("objective, cov, expect", [
        ("supergeo_total", False, True),
        ("supergeo_total", True, False),
        ("ss_res", False, False),
        ("r2", False, False),
        ("weighted", False, False),
    ])
    def test_they_reach_both_kernels_only_for_the_totals_without_covariates(self, objective, cov, expect,
                                                                            monkeypatch):
        import inspect

        from mlsynth.utils.pangeo_helpers import streamed as S
        seen = []

        def spy(real):
            at = list(inspect.signature(real.py_func).parameters).index("tk")

            def call(*args):
                seen.append((real.__name__, args[at]))
                return real(*args)
            return call

        monkeypatch.setattr(col, "_score_stored", spy(col._score_stored))
        monkeypatch.setattr(col, "_score_pass", spy(col._score_pass))
        rng = np.random.default_rng(3)
        Y = rng.normal(size=(7, 5))
        kw = dict(objective=objective)
        if objective == "weighted":
            kw.update(weights=np.ones(5))
        if cov:
            kw.update(cov=rng.normal(size=(7, 1)), cov_scales=np.ones(1))
        col.score_columns(np.arange(7), Y, 2, **kw)
        sc = S.Scorer(np.arange(7), Y, 2, **kw)
        sc.run(0, np.zeros(7), 0.0, keep=3)
        sc.score([(0, 1, 2, 3)])
        assert {f for f, _ in seen} == {"_score_stored", "_score_pass"}
        assert all((d is not None) == expect for _, d in seen)

    @pytest.mark.parametrize("path", ["stored", "streamed"])
    @pytest.mark.parametrize("objective, expect", [("supergeo_total", True), ("ss_res", False)])
    def test_both_kernels_hand_them_to_the_totals_batch_scorer(self, path, objective, expect, monkeypatch):
        # each kernel's Python body (py_func) looks the batch scorers up at the call, where they can be watched; the
        # compiled kernels call the same body. Each batch goes to one of the two, the totals one where the data are given
        from mlsynth.utils.pangeo_helpers import streamed as S
        seen = []

        def spy(name, real):
            def call(*args):
                seen.append(name)
                return real(*args)
            return call

        Y = np.random.default_rng(5).normal(size=(6, 4))
        want = col.score_columns(np.arange(6), Y, 2, objective)
        monkeypatch.setattr(col, "_score_batch", spy("general", col._score_batch))
        monkeypatch.setattr(col, "_score_totals_batch", spy("totals", col._score_totals_batch))
        if path == "stored":
            monkeypatch.setattr(col, "_score_stored", col._score_stored.py_func)
            got = col.score_columns(np.arange(6), Y, 2, objective)
            assert np.array_equal(got.cost.view(np.int64), want.cost.view(np.int64))
        else:
            monkeypatch.setattr(col, "_score_pass", col._score_pass.py_func)
            sc = S.Scorer(np.arange(6), Y, 2, objective=objective)
            rows = [tuple(int(x) for x in g[g >= 0]) for g in want.members]
            assert np.array_equal(np.asarray(sc.score(rows)[0]).view(np.int64), want.cost.view(np.int64))
        assert seen and set(seen) == {"totals" if expect else "general"}

    def test_the_streamed_scores_are_the_stored_ones(self):
        # the passes' kernel takes the totals data as the stored pool's does: the rows rescored are the pool's rows
        from mlsynth.utils.pangeo_helpers import streamed as S
        Y = np.random.default_rng(4).integers(-3, 4, size=(8, 3)).astype(float)
        pool = col.score_columns(np.arange(8), Y, 3, "supergeo_total")
        sc = S.Scorer(np.arange(8), Y, 3, objective="supergeo_total")
        rows = [tuple(int(x) for x in g[g >= 0]) for g in pool.members]
        for name, a in zip(("cost", "cost_lo", "cost_up"), sc.score(rows)):
            b = getattr(pool, name)
            assert np.array_equal(np.asarray(a).view(np.int64), np.asarray(b).view(np.int64)), name


def _pruned(sk, tk, gk, fn=None):
    """The names ``fn`` (:func:`columns._score_batch` by default) assigns and the globals it reads after numba's branch
    pruning, for arguments ``sk``, ``tk`` and ``gk`` of the given kinds (``None`` or data) where it takes them, as the
    compiler prunes it before typing: numba's front end, then ``dead_branch_prune`` with the arguments' types, then
    the blocks left unreachable."""
    import inspect

    from numba.core import compiler, ir, types
    from numba.core.analysis import compute_cfg_from_blocks, dead_branch_prune
    fn = col._score_batch if fn is None else fn
    f = getattr(fn, "py_func", fn)
    fir = compiler.run_frontend(f)
    names = list(inspect.signature(f).parameters)
    data = types.UniTuple(types.float64[:], 2)
    targs = [types.int64] * len(names)
    for name, kind in (("sk", sk), ("tk", tk), ("gk", gk)):
        if name in names:
            targs[names.index(name)] = types.none if kind is None else (types.int64 if name == "gk" else data)
    dead_branch_prune(fir, targs)
    for lbl in compute_cfg_from_blocks(fir.blocks).dead_nodes():
        del fir.blocks[lbl]
    assigned, read = set(), set()
    for blk in fir.blocks.values():
        for stmt in blk.body:
            if isinstance(stmt, ir.Assign):
                assigned.add(stmt.target.name.split(".")[0])
                if isinstance(stmt.value, ir.Global):
                    read.add(stmt.value.name)
    return assigned, read


class TestWhatCompiles:
    """What each specialization of the batch scorer compiles. numba 0.68.1's ``dead_branch_prune``
    (``numba/core/analysis.py``) decides ``x is not None`` on an argument before typing only where the argument is
    typed ``None`` or carries a literal type, and resolves nothing for a tuple of arrays: a branch on data that are
    given keeps both sides. So each per-split scorer sits behind an argument that is ``None`` wherever that scorer
    never runs: the rule's loop behind ``sk``, the totals pass behind ``tk``, the general scorer behind ``gk``
    (:func:`columns._general_key`). The domain is finite, every objective with and without covariates and the rule
    on and off, and every point of it is checked."""

    @pytest.mark.parametrize("sk", [None, "data"])
    @pytest.mark.parametrize("tk", [None, "data"])
    def test_the_general_key_is_none_where_another_scorer_runs(self, sk, tk):
        gk = col._general_key(sk, tk)
        assert (gk is None) == (sk is not None or tk is not None)
        if gk is not None:
            assert gk == 0

    @pytest.mark.parametrize("obj", [0, 1, 2, 3])
    @pytest.mark.parametrize("has_cov", [False, True])
    @pytest.mark.parametrize("skip", [False, True])
    def test_each_specialization_compiles_the_one_scorer_that_runs(self, obj, has_cov, skip):
        sk = col._skip_data((None,) * 6 + (True, skip), 4, 2, obj, has_cov)
        tk = col._totals_data(np.zeros(1), np.zeros(1), obj, has_cov)
        gk = col._general_key(sk, tk)
        kinds = (None if sk is None else "data", None if tk is None else "data", gk)
        for kernel in (col._score_stored, col._score_pass):
            _, kread = _pruned(*kinds, fn=kernel)
            assert ("_score_totals_batch" in kread) == (tk is not None), kernel.__name__
            assert ("_score_batch" in kread) == (tk is None), kernel.__name__
        if tk is None:
            assigned, read = _pruned(*kinds)
            rule = "_estimates" in read
            general = "UA" in assigned and "_traj" in read
            assert rule == (sk is not None)
            assert general == (sk is None)

    def test_the_totals_batch_scorer_holds_no_trajectory_or_covariate_term(self):
        code = col._score_totals_batch.py_func.__code__
        assert not {"_traj", "_covterm", "_estimates"} & set(code.co_names)
        assert not {"UA", "UB"} & set(code.co_varnames)

    def test_the_general_batch_scorer_holds_no_totals_pass(self):
        # numba's front end (bytecode translation, IR processing, closure inlining) reads a function whole before its
        # first branch pruning, so a scorer written in the batch function is read by every specialization's compile:
        # written there, the totals pass cost the r2 specialization's front end 0.026 s (main 0.198 s, 0.224 s), and
        # moved into inlined helpers called there it cost the same (0.224 s), the calls as much as the code. Its own
        # function, which the kernels call where the totals data are given, costs the others nothing (0.194 s).
        code = col._score_batch.py_func.__code__
        assert not {"tt", "te", "a3", "dmin", "dch", "e3"} & set(code.co_varnames)
        assert {"tt", "te", "a3", "dmin", "dch", "e3"} <= set(col._score_totals_batch.py_func.__code__.co_varnames)

    def test_the_kernels_pass_the_key_after_the_totals_data(self):
        import inspect
        for f in (col._score_stored, col._score_pass):
            ps = list(inspect.signature(getattr(f, "py_func", f)).parameters)
            assert ps.index("gk") == ps.index("tk") + 1, f.__name__


class TestEdges:
    def test_a_single_pair(self):
        _assert_identical(*_reference(np.array([[1.0, 2.0], [3.0, 5.0]]), 1))

    def test_one_period(self):
        _assert_identical(*_reference(np.arange(6.0).reshape(6, 1), 3))

    def test_every_split_blocked_by_borders(self):
        Y = np.random.default_rng(1).normal(size=(4, 3))
        B = ~np.eye(4, dtype=bool)                   # every pair of markets shares a border
        pool, ref = _reference(Y, 2, borders=B)
        _assert_identical(pool, ref)
        assert np.all(pool.cost_lo == pool.cost) and np.all(pool.cost_up == pool.cost)

    def test_a_covariate_still_reaches_the_group_cost(self):
        # Covariates are scored by the per-split loop: the pool with one differs from the pool without.
        rng = np.random.default_rng(2)
        Y = rng.normal(size=(6, 4))
        X = rng.normal(size=(6, 1)) * 10.0
        idx = np.arange(6)
        a = col.score_columns(idx, Y, 2, "supergeo_total")
        b = col.score_columns(idx, Y, 2, "supergeo_total", cov=X, cov_scales=np.ones(1), cov_weights=np.ones(1))
        assert not np.array_equal(a.cost, b.cost)
        assert np.all(b.cost >= a.cost - 1e-12)

    def test_the_slack_admits_a_split_within_the_gap_whose_ratio_rounds_past_it(self):
        # The spends 0.1, 0.2, 0.3 under tau 5e-17: every pair is past the gap, and the triple's one split within it,
        # {0.1, 0.2} | {0.3}, computes a ratio of twice its exact gap, which only the slack admits (the general
        # scorer's case in test_pangeo_spend_gap.py, here through the totals batch scorer).
        Y = np.random.default_rng(4).normal(size=(3, 9)).cumsum(axis=1)
        gap = (np.array([0.1, 0.2, 0.3]), 5e-17)
        pool, ref = _reference(Y, 2, gap=gap)
        _assert_identical(pool, ref)
        j = col.column_index((0, 1, 2), 3)
        (cand,) = pool.candidates([j])
        assert sorted([sorted(cand["side_a"].tolist()), sorted(cand["side_b"].tolist())]) == [[0, 1], [2]]
        t = Y.sum(axis=1)
        assert pool.cost[j] == pytest.approx((t[0] + t[1] - t[2]) ** 2, rel=1e-12)
        M = pool.cost[col.column_index((0, 1), 3)]
        assert all(pool.cost[col.column_index(p, 3)] == M for p in ((0, 2), (1, 2)))
        assert pool.cost[j] < M

    def test_a_group_of_four_admits_its_splits_within_the_gap_whose_ratio_rounds_past_it(self):
        # The spends 0.1, 0.2, 0.3 and 0 at Q = 3: the group's two splits within the gap, {0.1, 0.2} | {0.3, 0} and
        # {0.1, 0.2, 0} | {0.3}, are admitted by the slack alone, and the scorer takes the cheaper.
        Y = np.random.default_rng(4).normal(size=(4, 9)).cumsum(axis=1)
        pool = col.score_columns(np.arange(4), Y, 3, "supergeo_total",
                                 spend_gap=(np.array([0.1, 0.2, 0.3, 0.0]), 5e-17))
        j = col.column_index((0, 1, 2, 3), 4)
        (cand,) = pool.candidates([j])
        t = Y.sum(axis=1)
        costs = {((0, 1), (2, 3)): (t[0] + t[1] - t[2] - t[3]) ** 2, ((0, 1, 3), (2,)): (t[0] + t[1] + t[3] - t[2]) ** 2}
        best = min(costs, key=costs.get)
        halves = sorted([sorted(cand["side_a"].tolist()), sorted(cand["side_b"].tolist())])
        assert halves == sorted([list(best[0]), list(best[1])])
        assert pool.cost[j] == pytest.approx(costs[best], rel=1e-12)


class TestFailures:
    def test_an_unknown_objective_is_refused(self):
        with pytest.raises(ValueError, match="Unknown objective"):
            col.score_columns(np.arange(4), np.ones((4, 2)), 2, "supergeo_totals")
