"""The clustering-start RCA's instruments (kstart_rca.py): kept share, SIM and the strata penalty."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import kstart_rca as kr


def test_kept_share_counts_whole_groups():
    groups = [np.array([0, 1]), np.array([2, 3, 4]), np.array([5, 6])]
    assert kr.kept_share(groups, [0, 0, 1, 1, 1, 2, 2]) == 1.0
    assert kr.kept_share(groups, [0, 1, 1, 1, 1, 2, 2]) == pytest.approx(2 / 3)
    assert kr.kept_share(groups, [0, 1, 0, 1, 0, 1, 0]) == 0.0


def test_sim_by_hand():
    X = np.array([[0.0], [0.0], [1.0], [1.0]])
    # pairs at distance 0 against the mean over all six pairs, 4 / 6
    assert kr.sim([np.array([0, 1]), np.array([2, 3])], X) == pytest.approx(0.0)
    assert kr.sim([np.array([0, 2]), np.array([1, 3])], X) == pytest.approx(1.0 / (4 / 6))


@settings(max_examples=200, deadline=None)
@given(st.integers(4, 12), st.integers(0, 10_000), st.floats(0.1, 100.0))
def test_sim_ignores_scale_and_the_labels_ignore_order(n, seed, c):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 3))
    perm = rng.permutation(n)
    groups = [perm[i:i + 2] for i in range(0, n - n % 2, 2)]
    assert kr.sim(groups, c * X) == pytest.approx(kr.sim(groups, X), rel=1e-9)
    lab = rng.integers(0, 3, size=n)
    assert kr.kept_share(groups, lab) == kr.kept_share(groups, 7 - lab)   # relabelling keeps the share
    assert kr.kept_share(groups, np.zeros(n, dtype=int)) == 1.0          # one stratum keeps every group


def test_random_labels_have_the_sizes():
    lab = kr.random_labels([5, 5, 4], np.random.default_rng(0))
    assert sorted(np.bincount(lab).tolist()) == [4, 5, 5]


def test_one_stratum_has_no_penalty_and_cut_strata_pay():
    from benchmarks.studies.supergeo import kstart as ks
    idx, Y = ks.panel("rw", 16, 0)
    _, tr = kr.b_trace(idx, Y, 2)
    whole, _ = kr.strata_cost(idx, Y, 2, np.zeros(16, dtype=int))
    assert whole == pytest.approx(tr["z"], rel=1e-9)
    cut, status = kr.strata_cost(idx, Y, 2, np.arange(16) % 2)
    assert cut >= tr["z"] * (1 - 1e-9) and status == ["optimal"]


def test_groups_of_maps_market_ids_to_positions():
    chosen = [{"members": np.array([30, 10])}, {"members": np.array([[20], [40]])}]
    got = kr.groups_of(chosen, np.array([10, 20, 30, 40]))
    assert [g.tolist() for g in got] == [[0, 2], [1, 3]]


def test_b_trace_reads_the_stages_in_order():
    # rw, 40 markets, Q = 2, seed 1: the quick search ends at 1.358 z*, POPMUSIC improves it, the proof starts there
    from benchmarks.studies.supergeo import kstart as ks
    idx, Y = ks.panel("rw", 40, 1)
    _, tr = kr.b_trace(idx, Y, 2)
    assert tr["status"] == "optimal" and tr["source"] == "quick_design"
    assert tr["pm_from"] == pytest.approx(tr["quick"], rel=1e-9)          # no start: POPMUSIC runs on the quick design
    assert tr["pm_to"] < tr["pm_from"] * (1 - 1e-6)                       # and improves it
    assert tr["proof_from"] == pytest.approx(tr["pm_to"], rel=1e-9)       # the proof starts from POPMUSIC's design
    assert tr["z"] <= tr["proof_from"] * (1 + 1e-9) and tr["proof_from"] < tr["quick"]


# --- the ladder (kstart_results/RCA.md) ------------------------------------------------------------------------------

def _same_solve(a, b):
    (ch_a, d_a), (ch_b, d_b) = a, b
    key = lambda ch: sorted(tuple(sorted(int(u) for u in np.asarray(g["members"]).ravel())) for g in ch)
    assert key(ch_a) == key(ch_b)
    for k in ("status", "search_nodes", "search_work", "proof_work", "start_popmusic_work"):
        assert d_a.get(k) == d_b.get(k), k


def test_rung_0_the_incident_small():
    """rw, 24 markets, Q = 2, seed 0: the quick search's design is the optimum, K's start costs 3.24 times it, the
    incumbent choice keeps the quick design, and the solve with K's start is the solve without one."""
    from benchmarks.studies.supergeo import kstart as ks
    idx, Y = ks.panel("rw", 24, 0)
    plain = ks.solve(idx, Y, 2, log=False)[:2]
    _, tr = kr.b_trace(idx, Y, 2)
    assert tr["quick"] == pytest.approx(tr["z"], rel=1e-9)
    start, _, _, info = ks.make_start("K", idx, Y, 2)
    assert info["strata_status"] == ["optimal"]
    with_k = ks.solve(idx, Y, 2, start=start, log=False)[:2]
    assert with_k[1]["start_upper"] > 1.5 * tr["z"]
    assert with_k[1]["search_start"] == "quick_design"
    _same_solve(plain, with_k)


@settings(max_examples=20, deadline=None)
@given(st.sampled_from(["rw", "ar1"]), st.sampled_from([8, 10, 12]), st.integers(0, 10_000), st.integers(0, 10_000))
def test_rung_3_a_start_above_the_quick_design_changes_nothing(gen, n, seed, draw):
    """The invariant the study's K, L and G arms meet on 50 of 50 panels: a start whose cost exceeds the quick
    search's design loses the incumbent choice (columns._incumbent), and the solve is the solve without a start."""
    from hypothesis import assume
    from benchmarks.studies.supergeo import kstart as ks
    from mlsynth.utils.pangeo_helpers import columns
    idx, Y = ks.panel(gen, n, seed)
    _, tr = kr.b_trace(idx, Y, 2)
    perm = np.random.default_rng(draw).permutation(n)
    start = [{"members": idx[perm[i:i + 2]]} for i in range(0, n, 2)]
    pool = columns.score_columns(idx, Y, 2)
    cost = sum(float(pool.cost[columns.column_index(tuple(sorted(int(p) for p in perm[i:i + 2])), n)])
               for i in range(0, n, 2))
    assume(cost > tr["quick"] * (1 + 1e-6))
    plain = ks.solve(idx, Y, 2, log=False)[:2]
    with_s = ks.solve(idx, Y, 2, start=start, log=False)[:2]
    assert with_s[1]["search_start"] == "quick_design"
    _same_solve(plain, with_s)


@pytest.mark.parametrize("gen,seed", [("rw", 0), ("rw", 1), ("rw", 2), ("ar1", 0), ("ar1", 1), ("ar1", 2)])
def test_rung_2_pairs_are_local_and_larger_groups_are_not(gen, seed):
    """The control for cause 2. At Q = 1 a group is a pair and costs the squared distance between the cost's rows
    (strata.cost_rows), so the optimum's pairs are close, k-means strata keep them, and the strata's design is near
    the optimum. At Q = 2 the optimum's groups are as spread as random pairs, the strata cut them, and the strata's
    design costs at least 1.5 times the optimum."""
    from benchmarks.studies.supergeo import kstart as ks
    from mlsynth.utils.pangeo_helpers import strata
    idx, Y = ks.panel(gen, 24, seed)
    X = strata.cost_rows(Y[idx], "ss_res")
    lab, _ = strata.balanced_kmeans(X, strata.split_sizes(24, ks.STRATUM), seed=0)
    out = {}
    for Q in (1, 2):
        ch, tr = kr.b_trace(idx, Y, Q)
        G = kr.groups_of(ch, idx)
        c, status = kr.strata_cost(idx, Y, Q, lab)
        assert status == ["optimal"]
        out[Q] = (kr.kept_share(G, lab), kr.sim(G, X), c / tr["z"])
    assert out[1][0] >= 0.8 and out[1][1] < 0.35 and out[1][2] < 1.25
    assert out[2][0] <= 0.2 and out[2][1] > 0.8 and out[2][2] > 1.5


def test_panel_record_cross_checks_the_strata_cost_against_the_pool():
    """panel_record, the function every RCA measurement ran through: the K strata's design priced from the pool
    equals the sum of the strata's optima, every penalty is at least 1, and the shares lie in [0, 1]."""
    from benchmarks.studies.supergeo import kstart as ks
    idx, Y = ks.panel("rw", 16, 0)
    rec = kr.panel_record("rw", 16, 2, 0, idx, Y, size=8, draws=1)
    assert sum(rec["group_sizes"]) == 16
    assert rec["K"]["pool_cost_over_z"] == pytest.approx(rec["K"]["penalty"], rel=1e-9)
    for name in ("K", "L", "R0"):
        assert rec[name]["penalty"] >= 1 - 1e-9 and 0.0 <= rec[name]["kept"] <= 1.0
        assert rec[name]["status"] == ["optimal"]
    assert rec["trace"]["z"] <= rec["trace"]["proof_from"] * (1 + 1e-9)


def test_emit_appends_one_json_line_and_names_the_panel(tmp_path, capsys):
    import json
    out = tmp_path / "r.jsonl"
    rec = dict(gen="rw", n=16, Q=2, seed=3, size=8, K={"penalty": 1.5})
    kr._emit(str(out), rec)
    kr._emit(str(out), rec)
    lines = out.read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[1]) == rec
    assert json.loads(capsys.readouterr().out.splitlines()[0]) == dict(gen="rw", n=16, Q=2, seed=3, size=8)


def test_the_pool_check_is_independent_of_the_strata_solves(monkeypatch):
    """A strata cost misread from the solves (here 10% high) shows as a pool check that disagrees with it."""
    from benchmarks.studies.supergeo import kstart as ks
    idx, Y = ks.panel("rw", 16, 0)
    true = kr.strata_cost
    monkeypatch.setattr(kr, "strata_cost", lambda *a: (1.1 * true(*a)[0], true(*a)[1]))
    rec = kr.panel_record("rw", 16, 2, 0, idx, Y, size=8, draws=1)
    assert rec["K"]["pool_cost_over_z"] == pytest.approx(rec["K"]["penalty"] / 1.1, rel=1e-9)


def test_inside_and_cheapest_ratio_by_hand():
    # four markets in strata {0, 1} and {2, 3}; five groups, rows padded with -1
    members = np.array([[0, 1, -1, -1], [2, 3, -1, -1], [0, 2, -1, -1], [1, 3, -1, -1], [0, 1, 2, 3]])
    cost = np.array([4.0, 6.0, 1.0, 2.0, 0.5])
    lab = np.array([0, 0, 1, 1])
    inside = kr.inside(members, lab)
    assert inside.tolist() == [True, True, False, False, False]
    # market 0: cheapest anywhere 0.5, inside 4.0; market 2: 0.5 and 6.0
    assert kr.cheapest_ratio(members, cost, inside, 4).tolist() == [8.0, 8.0, 12.0, 12.0]


@settings(max_examples=100, deadline=None)
@given(st.integers(4, 9), st.integers(0, 10_000))
def test_cheapest_ratio_is_at_least_one_and_one_stratum_cuts_nothing(n, seed):
    from itertools import combinations
    rng = np.random.default_rng(seed)
    groups = [g for k in (2, 3, 4) for g in combinations(range(n), k)]
    members = np.full((len(groups), 4), -1)
    for i, g in enumerate(groups):
        members[i, :len(g)] = g
    cost = rng.exponential(size=len(groups))
    lab = rng.integers(0, 2, size=n)
    lab[:2], lab[2:4] = 0, 1                       # each stratum holds a pair, so every market has a group inside
    ratio = kr.cheapest_ratio(members, cost, kr.inside(members, lab), n)
    assert np.all(ratio >= 1.0)
    one = kr.inside(members, np.zeros(n, dtype=int))
    assert one.all() and np.all(kr.cheapest_ratio(members, cost, one, n) == 1.0)


def test_cuts_record_on_a_small_panel():
    from benchmarks.studies.supergeo import kstart as ks
    idx, Y = ks.panel("rw", 16, 0)
    rec = kr.cuts_record("rw", 16, 2, 0, idx, Y, size=8)
    assert rec["groups"] == 2_500 and 0 < rec["share_inside"] < 1      # C(16,2) + C(16,3) + C(16,4) groups
    assert 0 <= rec["optimum_inside"] <= 1 and rec["cheapest_ratio_median"] >= 1
    assert 0 <= rec["optimum_rank_median"] <= rec["optimum_rank_max"] < rec["groups"]
    # the ranks, independently: the number of groups strictly cheaper than each of the optimum's groups
    from mlsynth.utils.pangeo_helpers import columns
    pool = columns.score_columns(idx, Y, 2)
    ch, _ = kr.b_trace(idx, Y, 2)
    rows = [columns.column_index(tuple(int(p) for p in g), 16) for g in kr.groups_of(ch, idx)]
    below = [int((pool.cost < pool.cost[r]).sum()) for r in rows]
    assert rec["optimum_rank_max"] == max(below) and rec["optimum_rank_median"] == float(np.median(below))
