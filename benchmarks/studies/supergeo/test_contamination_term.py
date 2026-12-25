import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from benchmarks.studies.supergeo import contamination_term as ct

ROOT = Path(__file__).resolve().parents[3]


def _weights(seed, n, density=0.5):
    rng = np.random.default_rng(seed)
    W = np.triu(rng.uniform(0.5, 3.0, (n, n)) * (rng.random((n, n)) < density), 1)
    return W + W.T


def _expected_border_by_coins(W, design):
    """The mean treated-control border of a design over every assignment of its groups' coins."""
    n, total = len(W), 0.0
    for coins in itertools.product((0, 1), repeat=len(design)):
        side = np.zeros(n)
        for (a, b), c in zip(design, coins):
            side[list(a)] = c
            side[list(b)] = 1 - c
        total += sum(W[u, v] for u in range(n) for v in range(u + 1, n) if side[u] != side[v])
    return total / 2 ** len(design)


def _matchings(units):
    """Every way to pair the units off."""
    if not units:
        yield []
        return
    u = units[0]
    for v in units[1:]:
        for m in _matchings([x for x in units if x not in (u, v)]):
            yield [(u, v)] + m


def test_splits_lists_every_group_and_split_once():
    assert ct.splits(4, 1) == [((i,), (j,)) for i in range(4) for j in range(i + 1, 4)]
    spl = ct.splits(4, 2)
    assert len(spl) == 6 + 4 * 3 + 3                 # pairs, 1 v 2 on each triple, 2 v 2 on the four
    assert len({(frozenset(a), frozenset(b)) for a, b in spl} | {(frozenset(b), frozenset(a)) for a, b in spl}) == 42
    assert all(1 <= len(a) <= len(b) <= 2 and not set(a) & set(b) for a, b in spl)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), q=st.sampled_from([1, 2]), data=st.data())
def test_the_terms_sum_to_the_expected_border_over_the_coins(seed, q, data):
    n = 6
    W = _weights(seed, n)
    order = data.draw(st.permutations(range(n)))
    sizes = [2, 2, 2] if q == 1 else data.draw(st.sampled_from([[2, 2, 2], [3, 3], [4, 2], [2, 4]]))
    design, at = [], 0
    for size in sizes:
        g = order[at:at + size]
        at += size
        cut = 1 if size < 4 else 2
        design.append((tuple(g[:cut]), tuple(g[cut:])))
    h = sum(float(ct.border_term(W, np.array([a]), np.array([b]))[2][0]) for a, b in design)
    assert h == pytest.approx(_expected_border_by_coins(W, design), rel=1e-12, abs=1e-12)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000))
def test_the_term_is_at_least_half_the_border_between_halves(seed):
    W = _weights(seed, 7)
    shapes = ct.by_shape(ct.splits(7, 2))
    for _, IA, IB in shapes.values():
        X, S, h = ct.border_term(W, IA, IB)
        assert np.all(h >= 0.5 * X - 1e-12) and np.all(X >= 0) and np.all(S >= 0)


def test_a_pairs_term_is_a_quarter_of_its_degrees_plus_half_its_border():
    W = _weights(3, 5, density=1.0)
    X, S, h = ct.border_term(W, np.array([[0]]), np.array([[3]]))
    assert S[0] == 0.0 and X[0] == W[0, 3]
    assert h[0] == pytest.approx((W[0].sum() + W[3].sum()) / 4 + W[0, 3] / 2)


def test_cheapest_design_is_the_brute_force_optimum_and_none_without_a_partition():
    rng = np.random.default_rng(0)
    spl = ct.splits(6, 1)
    group_of = [tuple(sorted(a + b)) for a, b in spl]
    score = rng.uniform(1, 2, len(spl))
    sel = ct.cheapest_design(group_of, score, 6)
    assert sorted(u for j in sel for u in group_of[j]) == list(range(6))
    best = min(sum(score[group_of.index(p)] for p in m) for m in _matchings(list(range(6))))
    assert score[sel].sum() == pytest.approx(best)
    assert ct.cheapest_design(group_of, np.full(len(spl), np.inf), 6) is None
    without_five = np.where([5 in g for g in group_of], np.inf, score)
    assert ct.cheapest_design(group_of, without_five, 6) is None
    # every market sits in some pair, and three markets have no partition into pairs
    odd = ct.splits(3, 1)
    assert ct.cheapest_design([tuple(sorted(a + b)) for a, b in odd], np.ones(3), 3) is None


def test_region_is_connected_and_refuses_a_size_it_cannot_reach():
    names, W, A = ct.load_markets(ROOT)
    assert W.shape == (len(names), len(names)) and np.allclose(W, W.T) and not W.diagonal().any()
    assert A.shape[1] == len(names) and np.isfinite(A).all()
    idx = ct.region(np.random.default_rng(1), W, 12)
    assert len(set(idx.tolist())) == 12
    for pos in range(1, 12):
        assert W[idx[pos], idx[:pos]].sum() > 0          # each market borders one that joined before it
    with pytest.raises(ValueError, match="between 1 and"):
        ct.region(np.random.default_rng(1), W, len(W) + 1)


def test_coin_errors_on_one_pair_whose_markets_border():
    W = np.array([[0.0, 2.0], [2.0, 0.0]])
    spl = [((0,), (1,))]
    delta = np.array([0.7])
    coin = np.array([[1.0], [-1.0]] * 8)
    aa, expo, mse = ct.coin_errors([0], spl, delta, W, tau=2.0, rhos=(0.0, 0.5), coin=coin)
    assert aa == pytest.approx(0.49) and expo == 1.0       # the control market's one neighbour is treated
    assert mse[0.0] == pytest.approx(aa) and mse[0.5] == pytest.approx(aa + 1.0)
    _, expo0, mse0 = ct.coin_errors([0], spl, delta, np.zeros((2, 2)), tau=2.0, rhos=(0.5,), coin=coin)
    assert expo0 == 0.0 and mse0[0.5] == pytest.approx(aa)


def test_smoke_run_and_show(tmp_path):
    out = tmp_path / "log"
    ct.run(ROOT, out, n=8, q=1, reps=2, ks=(0.1, 100.0))
    lines = out.read_text().splitlines()
    assert lines[0].startswith("# n=8 Q=1 reps=2") and lines[-1] == "# done"
    rows = [json.loads(x) for x in lines if x.startswith("{")]
    assert [(r["world"], r["design"]) for r in rows] == [
        (w, d) for w in ct.WORLDS for d in ("plain", "hard", "soft 0.1", "soft 100.0")]
    for r in rows:
        assert r["fits"] + r["infeasible"] == 2
        if r["design"] == "plain":
            assert r["cost_rel"] == 1.0 and all(r[f"rmse_rel_{x}"] == 1.0 for x in ct.RHOS)
        if r["fits"] == 2:
            assert r["cost_rel"] >= 1.0 - 1e-12 and 0.0 <= r["exposure"] <= 1.0
    # for pairs a heavy soft term is the hard rule wherever that rule has a design
    hard, heavy = rows[1], rows[3]
    if hard["infeasible"] == 0:
        assert heavy["share"] == pytest.approx(hard["share"]) and heavy["cost_rel"] == pytest.approx(hard["cost_rel"])
    text = ct.show([str(out)])
    assert "B plain" in text and "A soft 0.1" in text and "# n=8 Q=1 reps=2" in text


def test_main_refuses_a_malformed_command():
    with pytest.raises(SystemExit):
        ct.main(["run", "only-a-root"])
