"""PANGEO's automatic choice can search the pair count as well as the group size (``q_pair_search``).

The automatic choice designs each group size Q once, at the cheapest design, and scores it by its held-out program
MDE. The cheapest design at a size tends to hold few, large groups, and the MDE's multiplier falls as the pair count
K rises, so designs between the sizes' cheapest ones can have a lower MDE and are never tried. With
``q_pair_search`` each size is designed at rising floors on the pair count (``min_pairs``), each floor one past the
count the last design held, and every design is a row of the sweep that ``q_selection`` chooses from. These tests
pin:

* the two closed forms that bound a size's floors: the fewest pairs at which the sign-flip test can reject
  (``_detectable_pairs``), below which a single arm's design has an infinite MDE, and the last floor at which the
  size's cap on a half can bind (``_last_floor``), past which the design is a smaller size's;
* the path: every row is the exact design at its size and floor, the floors rise by one past the count found, and
  the size's groups are scored once (CLAUDE.md invariant 12);
* the choice: the row of least score, reproducible from ``q_selected`` and ``q_pair_floor``, and never scored
  above the choice without the search;
* ``columns.solve_exact(pools=...)``: an arm's groups are scored once into the dict and solved from it after,
  unchanged by the solves.
"""

from __future__ import annotations

import collections
import itertools
import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError, MlsynthEstimationError
from mlsynth.utils.pangeo_helpers import columns, effects, pipeline, power


def _panel(seed: int, n: int, T: int = 24) -> np.ndarray:
    r = np.random.default_rng(seed)
    F = np.cumsum(r.normal(size=(2, T)), 1) * 0.3 + r.normal(size=(2, T))
    return 100 + 10 * r.normal(size=(n, 1)) + r.normal(size=(n, 2)) @ F + r.normal(size=(n, T))


def _long(Y: np.ndarray, first_arm=None) -> pd.DataFrame:
    """The panel in long form; ``first_arm`` markets in arm A and the rest in arm B (all in A when None)."""
    n, T = Y.shape
    arm = ["A" if first_arm is None or i < first_arm else "B" for i in range(n)]
    return pd.DataFrame({"unit": np.repeat([f"u{i:02d}" for i in range(n)], T), "time": np.tile(np.arange(T), n),
                         "sales": Y.ravel(), "arm": np.repeat(arm, T)})


def _cfg(Y, first_arm=None, **kw):
    """The judged design is returned (``refit_design=False``): these tests read the search's own designs, one a row.
    The design made again on every week at the chosen size and floor is ``test_pangeo_refit.py``'s."""
    return {"df": _long(Y, first_arm), "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time",
            "display_graphs": False, "refit_design": False, **kw}


def _fit(Y, first_arm=None, **kw):
    return PANGEO(_cfg(Y, first_arm, **kw)).fit()


def _groups(res):
    return tuple(sorted((arm, tuple(sorted(p.treatment + p.control)))
                        for arm, d in res.arm_designs.items() for p in d.pairs))


PANEL = 0          # the seed of the 16-market panel the fixtures fit


def _feasible(sweep):
    return [r for r in sweep if r["feasible"]]


@pytest.fixture(scope="module")
def searched():
    """Sixteen markets, one arm, the search on."""
    return _fit(_panel(PANEL, 16), q_pair_search=True)


@pytest.fixture(scope="module")
def unsearched():
    return _fit(_panel(PANEL, 16))


# ---------------------------------------------------------------------------------------------------- closed forms

@pytest.mark.parametrize("alpha, pairs", [(0.05, 6), (0.10, 5), (0.01, 8), (0.5, 2), (0.20, 4)])
def test_the_fewest_detectable_pairs_at_the_usual_levels(alpha, pairs):
    """The sign-flip test rejects only when ``floor(alpha 2^K) >= 2``: 6 pairs at 5%, 5 at 10%, 8 at 1%."""
    assert pipeline._detectable_pairs(alpha) == pairs


@given(alpha=st.floats(min_value=1e-9, max_value=1 - 1e-9))
@settings(max_examples=200, deadline=None)
def test_the_fewest_detectable_pairs_is_the_first_count_the_test_can_reject_at(alpha):
    """At the count returned the reported test's power has a form; one pair fewer, it never rejects. With no count
    returned, it rejects at none: past the enumeration limit the test's form is one for every count."""
    K = pipeline._detectable_pairs(alpha)
    if K is None:
        assert all(power._flip_regime(k, alpha) == "undetectable"
                   for k in (*range(1, effects.EXACT_SIGN_PATTERNS + 3), 100, 10_000))
        return
    assert K >= 1
    assert power._flip_regime(K, alpha) != "undetectable"
    assert K == 1 or power._flip_regime(K - 1, alpha) == "undetectable"


def test_a_level_below_one_drawn_pattern_has_no_detectable_count():
    """Past the enumeration limit the pair-level test's p-value is at least one over its patterns, so a level below
    that is rejected at no count of pairs, and the count asked for is None, not a search that never ends."""
    below, above = 0.9 / effects.DRAWN_SIGN_PATTERNS, 1.2 / effects.DRAWN_SIGN_PATTERNS
    assert pipeline._detectable_pairs(below) is None
    assert pipeline._detectable_pairs(1e-9) is None
    assert pipeline._detectable_pairs(above) == effects.EXACT_SIGN_PATTERNS + 1     # the first drawn count
    assert pipeline._detectable_pairs(2.0 / 2 ** effects.EXACT_SIGN_PATTERNS) == effects.EXACT_SIGN_PATTERNS


def test_the_search_at_an_undetectable_level_is_the_sweep_without_it():
    """With no detectable count every design's MDE is infinite and no floor can help: the fit returns, and its
    sweep is the one without the search."""
    Y = _panel(PANEL, 12)
    on = _fit(Y, q_pair_search=True, power_alpha=1e-6)
    off = _fit(Y, power_alpha=1e-6)
    rows = lambda res: [(r["q"], r["min_pairs"], r["feasible"], r["n_program_pairs"]) for r in res.metadata["q_sweep"]]
    assert rows(on) == rows(off)
    assert _groups(on) == _groups(off)
    assert all(r["mean_program_mde_pct"] is None or not np.isfinite(r["mean_program_mde_pct"])
               for r in on.metadata["q_sweep"])


def _largest_half(n: int, q: int, floor: int):
    """By listing every multiset of group sizes: the largest half any design of ``n`` markets with at least
    ``floor`` groups, each half at most ``q``, can hold; None when there is no such design."""
    best = None

    def walk(left, least, count, largest):
        nonlocal best
        if left == 0:
            if count >= floor:
                best = largest if best is None else max(best, largest)
            return
        for s in range(least, min(2 * q, left) + 1):
            if left - s == 1:
                continue
            walk(left - s, s, count + 1, max(largest, min(q, s - 1)))

    walk(n, 2, 0, 0)
    return best


@given(n=st.integers(2, 16), q=st.integers(1, 6), floor=st.integers(1, 8))
@settings(max_examples=300, deadline=None)
def test_with_enough_groups_no_half_reaches_the_size_cap(n, q, floor):
    """A design with at least ``floor`` groups leaves one group at most ``n - 2 (floor - 1)`` markets, and a half
    of it one fewer: no half exceeds ``n - 2 floor + 1``, so a larger cap than that does not bind."""
    largest = _largest_half(n, q, floor)
    if largest is None:
        return
    assert largest <= max(1, min(q, n - 2 * floor + 1))


@pytest.mark.parametrize("sizes, q, last", [
    ([24], 1, 12), ([24], 2, 11), ([24], 3, 11), ([24], 4, 10), ([24], 6, 9), ([13], 2, 6), ([13], 3, 5),
    ([12, 20], 2, 6), ([12, 20], 6, 6), ([12, 14], 6, 4), ([2], 1, 1), ([3], 2, 1),
])
def test_the_last_floor_a_size_is_designed_at(sizes, q, last):
    """``min(n_min // 2, (n_max + 1 - q) // 2)``: the smallest arm's most pairs, and the last floor at which a half
    of ``q`` markets fits the largest arm."""
    assert pipeline._last_floor(sizes, q) == last


@given(sizes=st.lists(st.integers(2, 40), min_size=1, max_size=3), q=st.integers(1, 8))
@settings(max_examples=300, deadline=None)
def test_past_the_last_floor_the_size_cap_cannot_bind_in_any_arm(sizes, q):
    """One floor past the last, every arm's largest possible half is below ``q``; at the last, some arm's reaches
    it (when the arms can hold that many pairs at all)."""
    last = pipeline._last_floor(sizes, q)
    assert last <= min(sizes) // 2
    assert all(n - 2 * (last + 1) + 1 < q for n in sizes) or last == min(sizes) // 2
    if 1 <= last < min(sizes) // 2:
        assert max(sizes) - 2 * last + 1 >= q


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("n", [10, 11])
def test_past_the_last_floor_the_design_is_a_smaller_sizes(n, q):
    """The closed form against the solver: at a floor past the last, the exact design at size ``q`` costs what the
    exact design at the smaller size the floor leaves room for costs."""
    Y = _panel(7 + n, n)[:, :16]
    idx = np.arange(n)
    for floor in range(pipeline._last_floor([n], q) + 1, n // 2 + 1):
        smaller = n - 2 * floor + 1
        assert smaller < q
        if smaller == 1 and n % 2:
            continue
        at_q = columns.solve_exact(idx, Y, q, min_pairs=floor)[1]["objective_value"]
        if smaller == 1:
            pairs = columns.score_columns(idx, Y, 1).candidates()
            at_smaller = pipeline.solve_pairs(pairs, idx, min_pairs=floor)[1]["objective_value"]
        else:
            at_smaller = columns.solve_exact(idx, Y, smaller, min_pairs=floor)[1]["objective_value"]
        assert at_q == pytest.approx(at_smaller, rel=1e-9)


@pytest.mark.parametrize("min_pairs, q, n_arms, first", [
    (1, 2, 1, 6), (1, 1, 1, 1), (7, 3, 1, 7), (1, 2, 2, 1), (3, 4, 2, 3), (6, 2, 1, 6),
])
def test_the_first_floor_a_size_is_designed_at(min_pairs, q, n_arms, first):
    """One arm past pairs starts at the first detectable count (a design with fewer pairs has an infinite MDE, and
    one with that many at a lower floor is the design at this one). Pairs alone hold every pair they can, and with
    several arms the program's count is their sum, so both start at the floor asked for."""
    assert pipeline._first_floor(min_pairs, q, n_arms, 6) == first


# -------------------------------------------------------------------------------------------------------- the path

def test_smoke_the_search_returns_a_design_with_its_rows(searched):
    md = searched.metadata
    assert md["q_auto_selected"] is True and md["q_pair_search"] is True
    rows = md["q_sweep"]
    assert rows and all({"q", "min_pairs", "feasible", "n_program_pairs", "mean_program_mde_pct", "mde_se",
                         "rand_floor"} <= set(r) for r in rows)
    chosen = [r for r in rows if r["q"] == md["q_selected"] and r["min_pairs"] == md["q_pair_floor"]]
    assert len(chosen) == 1 and chosen[0]["feasible"]
    assert len(searched.arm_designs["A"].pairs) == chosen[0]["n_program_pairs"]
    assert math.isfinite(chosen[0]["mean_program_mde_pct"])


def test_without_the_search_the_sweep_is_one_row_a_size(unsearched):
    """The option is off by default: one row a size, at the floor asked for, as before it existed."""
    md = unsearched.metadata
    assert md["q_pair_search"] is False and md["q_pair_floor"] == 1
    assert [r["q"] for r in md["q_sweep"]] == list(range(1, len(md["q_sweep"]) + 1))
    assert all(r["min_pairs"] == 1 for r in md["q_sweep"])


def test_each_sizes_floors_rise_one_past_the_count_found(searched):
    """The floors of a size start at the first detectable count (pairs alone, at the floor asked for) and each next
    floor is one past the pairs the last design held, up to the size's last floor."""
    rows = searched.metadata["q_sweep"]
    detect = pipeline._detectable_pairs(0.05)
    assert {r["q"] for r in rows} >= {1, 2}
    for q, group in itertools.groupby(rows, key=lambda r: r["q"]):
        group = list(group)
        assert group[0]["min_pairs"] == (1 if q == 1 else detect)
        for prev, nxt in zip(group, group[1:]):
            assert nxt["min_pairs"] == prev["n_program_pairs"] + 1
        assert all(r["n_program_pairs"] >= r["min_pairs"] for r in group)
        assert all(r["min_pairs"] <= pipeline._last_floor([16], q) for r in group)
        assert group[-1]["n_program_pairs"] + 1 > pipeline._last_floor([16], q)


def test_every_row_is_the_exact_design_at_its_size_and_floor(searched):
    """A row's count and score are those of the fit at its size and floor asked for outright."""
    Y = _panel(PANEL, 16)
    for row in searched.metadata["q_sweep"]:
        direct = _fit(Y, max_supergeo_size=row["q"], min_pairs=row["min_pairs"])
        assert len(direct.arm_designs["A"].pairs) == row["n_program_pairs"]
        assert pipeline._design_mde(direct, None) == row["mean_program_mde_pct"]


def test_the_design_returned_is_the_fit_at_the_size_and_floor_reported(searched):
    md = searched.metadata
    direct = _fit(_panel(PANEL, 16), max_supergeo_size=md["q_selected"], min_pairs=md["q_pair_floor"])
    assert _groups(direct) == _groups(searched)
    assert direct.assignment == searched.assignment


def test_the_row_chosen_has_the_least_score_and_the_first_of_equals(searched):
    md = searched.metadata
    rows = _feasible(md["q_sweep"])
    best = min(r["mean_program_mde_pct"] for r in rows)
    first = next(r for r in rows if r["mean_program_mde_pct"] == best)
    assert (md["q_selected"], md["q_pair_floor"]) == (first["q"], first["min_pairs"])


def test_the_search_changes_the_design_on_this_panel(searched, unsearched):
    """The reproduction: without the search the choice is between the sizes' cheapest designs; with it a design
    between them scores lower."""
    assert _groups(searched) != _groups(unsearched)
    score = pipeline._design_mde
    assert score(searched, None) < score(unsearched, None)


def test_a_sizes_groups_are_scored_once_whatever_its_floors(monkeypatch):
    """Invariant 12: the floors of a size share its scored groups."""
    calls = []
    scored = columns.score_columns

    def counting(idx, Y, q, **kw):
        calls.append(int(q))
        return scored(idx, Y, q, **kw)

    monkeypatch.setattr(columns, "score_columns", counting)
    res = _fit(_panel(PANEL, 16), q_pair_search=True)
    floors = collections.Counter(r["q"] for r in res.metadata["q_sweep"])
    several = {q for q, count in floors.items() if count > 1}
    assert several, "no size of this panel has more than one floor"
    assert len(calls) == len(set(calls)), "a size's groups were scored more than once"
    assert several <= set(calls) <= set(floors)


def test_the_search_is_silent(capsys):
    """Nothing is printed."""
    _fit(_panel(2, 12), q_pair_search=True)
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


@given(seed=st.integers(0, 10_000), n=st.integers(12, 15))
@settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_the_search_never_scores_above_the_choice_without_it(seed, n):
    """Every design the plain sweep can choose is a row of the search or has an infinite score, so under
    ``mde_min`` the search's score is at most the plain choice's."""
    Y = _panel(seed, n)
    plain, search = _fit(Y), _fit(Y, q_pair_search=True)
    assert pipeline._design_mde(search, None) <= pipeline._design_mde(plain, None)
    for q, group in itertools.groupby(search.metadata["q_sweep"], key=lambda r: r["q"]):
        floors = [r["min_pairs"] for r in group]
        assert floors == sorted(set(floors))


# ----------------------------------------------------------------------------------------------------------- edges

def test_too_few_markets_for_a_detectable_design_leave_the_sweep_as_it_was():
    """Ten markets hold five pairs at most, and the test rejects at 5% from six: no floor can help, so the search
    designs what the plain sweep designs."""
    Y = _panel(3, 10)
    plain, search = _fit(Y), _fit(Y, q_pair_search=True)
    assert search.metadata["q_sweep"] == plain.metadata["q_sweep"]
    assert _groups(search) == _groups(plain)
    assert search.metadata["q_pair_search"] is True


def test_an_odd_count_of_markets_is_searched():
    """Thirteen markets: pairs alone leave one out; from size 2 the last floor is six groups, one of three."""
    res = _fit(_panel(4, 13), q_pair_search=True)
    rows = res.metadata["q_sweep"]
    at_two = [r for r in rows if r["q"] == 2]
    assert at_two and at_two[-1]["n_program_pairs"] == 6
    assert sum(len(p.treatment) + len(p.control) for p in res.arm_designs["A"].pairs) in (12, 13)


def test_two_arms_start_at_the_floor_asked_for_and_step_past_the_smaller_count():
    """With several arms the floor holds in each, the program's count is their sum, and the next floor is one past
    the arm with the fewest pairs. Arms of 8 and 14 markets: no floor passes the smaller arm's four pairs."""
    Y = _panel(5, 22)
    res = _fit(Y, first_arm=8, q_pair_search=True)
    rows = res.metadata["q_sweep"]
    assert {r["q"] for r in rows} >= {1, 2} and all(r["min_pairs"] <= 4 for r in rows)
    unequal = 0
    for q, group in itertools.groupby(rows, key=lambda r: r["q"]):
        group = list(group)
        assert group[0]["min_pairs"] == 1
        assert all(r["min_pairs"] <= pipeline._last_floor([8, 14], q) for r in group)
        for prev, nxt in zip(group, group[1:]):
            direct = _fit(Y, first_arm=8, max_supergeo_size=q, min_pairs=prev["min_pairs"])
            counts = [len(d.pairs) for d in direct.arm_designs.values()]
            assert nxt["min_pairs"] == min(counts) + 1
            unequal += min(counts) != max(counts)
            unequal += min(counts) != prev["min_pairs"]
    assert unequal, "no step of this panel tells the fewest pairs from the most, or from the floor"
    md = res.metadata
    direct = _fit(Y, first_arm=8, max_supergeo_size=md["q_selected"], min_pairs=md["q_pair_floor"])
    assert _groups(direct) == _groups(res)


@pytest.mark.parametrize("first, rest, searched_", [(4, 8, True), (4, 6, False), (6, 6, True), (2, 8, False)])
def test_the_search_runs_when_the_arms_together_can_hold_a_detectable_count(monkeypatch, first, rest, searched_):
    """The count the test reads is the program's, the sum over arms: arms of 4 and 8 markets hold six pairs between
    them, the first detectable count at 5%, and arms of 4 and 6 hold five, where every design's MDE is infinite and
    the sweep is the plain one (no pool kept, one design a size)."""
    kept = []

    def recording(inputs, **kw):
        kept.append(kw.get("pools") is not None)
        return _REAL_RUN(inputs, **kw)

    rows, _ = _sweep(monkeypatch, recording, Y=_panel(8, first + rest), first_arm=first)
    assert kept and all(k == searched_ for k in kept)
    if not searched_:
        assert [r["q"] for r in rows] == sorted({r["q"] for r in rows}) and all(r["min_pairs"] == 1 for r in rows)


def test_a_design_short_of_its_floor_cannot_stall_the_path(monkeypatch):
    """The floors rise strictly whatever a design holds: a design returned with fewer pairs than its floor (which the
    exact solve never returns) moves the path one floor on, not back."""
    calls, short_of = [], []

    def short(inputs, **kw):
        calls.append((kw["max_supergeo_size"], kw["min_pairs"]))
        assert len(calls) < 40, "the path did not rise"
        res = _REAL_RUN(inputs, **{**kw, "min_pairs": 1, "pools": None})
        short_of.append(len(res.arm_designs["A"].pairs) < kw["min_pairs"])
        return res

    rows, _ = _sweep(monkeypatch, short)
    assert any(short_of)
    by_size = {q: [f for s_, f in calls if s_ == q] for q in {c[0] for c in calls}}
    assert by_size[2] == [6, 7] and by_size[3] == [6, 7] and by_size[4] == [6]
    assert [(r["q"], r["min_pairs"]) for r in rows] == calls


def test_twelve_markets_leave_the_search_the_pairs_alone():
    """Twelve markets hold six pairs, the first detectable count: the search is on, each larger size's last floor is
    five, below its first, and the one design left is the pairs'."""
    res = _fit(_panel(6, 12), q_pair_search=True)
    assert [(r["q"], r["min_pairs"], r["n_program_pairs"]) for r in res.metadata["q_sweep"]] == [(1, 1, 6)]
    assert res.metadata["q_selected"] == 1 and len(res.arm_designs["A"].pairs) == 6


def test_a_floor_asked_for_above_the_detectable_count_is_where_the_search_starts():
    res = _fit(_panel(1, 16), q_pair_search=True, min_pairs=7)
    rows = res.metadata["q_sweep"]
    assert all(r["min_pairs"] >= 7 and r["n_program_pairs"] >= 7 for r in _feasible(rows))
    assert len(res.arm_designs["A"].pairs) >= 7


def test_the_one_se_rule_chooses_among_the_searched_rows():
    """``pareto_1se`` reads the same rows: the most pairs within one standard error of the best score."""
    Y = _panel(1, 14)
    res = _fit(Y, q_pair_search=True, q_selection="pareto_1se")
    md = res.metadata
    rows = _feasible(md["q_sweep"])
    row = pipeline._select_row(md["q_sweep"], method="pareto_1se", q_min_pairs=1)
    assert (md["q_selected"], md["q_pair_floor"]) == (row["q"], row["min_pairs"])
    best = min(rows, key=lambda r: r["mean_program_mde_pct"])
    assert row["n_program_pairs"] >= best["n_program_pairs"]
    assert row["mean_program_mde_pct"] <= best["mean_program_mde_pct"] + best["mde_se"]


def test_select_row_returns_the_row_and_select_q_its_size():
    sweep = [
        {"q": 1, "min_pairs": 1, "feasible": True, "n_program_pairs": 8, "mean_program_mde_pct": 3.0, "mde_se": 0.5},
        {"q": 2, "min_pairs": 6, "feasible": True, "n_program_pairs": 6, "mean_program_mde_pct": 2.0, "mde_se": 0.4},
        {"q": 2, "min_pairs": 7, "feasible": True, "n_program_pairs": 7, "mean_program_mde_pct": 2.3, "mde_se": 0.4},
        {"q": 3, "min_pairs": 6, "feasible": False, "n_program_pairs": 0, "mean_program_mde_pct": None,
         "mde_se": None},
    ]
    assert pipeline._select_row(sweep, method="mde_min", q_min_pairs=1) is sweep[1]
    assert pipeline._select_row(sweep, method="pareto_1se", q_min_pairs=1) is sweep[2]
    assert pipeline._select_q(sweep, method="pareto_1se", q_min_pairs=1) == 2
    assert pipeline._select_row(sweep[3:], method="mde_min", q_min_pairs=1) is None
    assert pipeline._select_q(sweep[3:], method="mde_min", q_min_pairs=1) is None


# -------------------------------------------------------------------------------------------------------- failures

@pytest.mark.parametrize("extra, match", [
    (dict(max_supergeo_size=2), "max_supergeo_size=2 names the size"),
    (dict(max_stratum_size=8), "not built with max_stratum_size"),
    (dict(strata="region"), "not built with strata"),
])
def test_the_config_refuses_the_search_where_it_cannot_act(extra, match):
    """A size given leaves no sweep to search, and strata, given or automatic, hold a floor stratum by stratum. The
    config refuses before any data is read."""
    Y = _panel(1, 16)
    cfg = _cfg(Y, q_pair_search=True, **extra)
    cfg["df"]["region"] = np.repeat(["n", "s"] * 8, Y.shape[1])
    with pytest.raises(MlsynthConfigError, match="Invalid PANGEO configuration(.|\n)*" + match):
        PANGEO(cfg)
    cfg["q_pair_search"] = False
    assert PANGEO(cfg) is not None


@pytest.mark.parametrize("value", ["yes", 1, None, 0.5])
def test_the_option_is_a_bool(value):
    with pytest.raises(MlsynthConfigError, match="Invalid PANGEO configuration(.|\n)*q_pair_search"):
        PANGEO(_cfg(_panel(1, 14), q_pair_search=value))


_REAL_RUN = pipeline.run_pangeo


def _sweep(monkeypatch, run, Y=None, first_arm=None):
    """``_sweep_designs``'s return with the search on, in a fit (of 16 markets unless ``Y`` is given) whose sweep
    designs through ``run``."""
    captured = {}
    sweep_designs = pipeline._sweep_designs

    def capture(inputs, **kw):
        captured["out"] = sweep_designs(inputs, **kw)
        return captured["out"]

    monkeypatch.setattr(pipeline, "_sweep_designs", capture)
    monkeypatch.setattr(pipeline, "run_pangeo", run)
    _fit(_panel(1, 16) if Y is None else Y, first_arm, q_pair_search=True)
    return captured["out"]


def test_a_floor_with_no_design_is_a_row_and_ends_its_sizes_path(monkeypatch):
    """A floor the constraints leave no design at is reported as a row, not dropped, and the size goes no further."""
    asked = []

    def failing(inputs, **kw):
        asked.append((kw["max_supergeo_size"], kw["min_pairs"]))
        if kw["max_supergeo_size"] == 2 and kw["min_pairs"] >= 7:
            raise MlsynthEstimationError("no design at this floor")
        return _REAL_RUN(inputs, **kw)

    sweep, results = _sweep(monkeypatch, failing)
    at_two = [r for r in sweep if r["q"] == 2]
    assert len(at_two) >= 2
    assert [r["feasible"] for r in at_two] == [True] * (len(at_two) - 1) + [False]
    assert at_two[-1]["min_pairs"] == 7 and at_two[-1]["mean_program_mde_pct"] is None
    assert at_two[-1]["n_program_pairs"] == 0
    assert (2, 7) not in results and (2, 6) in results
    assert max(k for q, k in asked if q == 2) == 7


def test_a_first_floor_with_no_design_is_an_infeasible_size_as_before(monkeypatch):
    def failing(inputs, **kw):
        if kw["max_supergeo_size"] == 3:
            raise MlsynthEstimationError("no design at this size")
        return _REAL_RUN(inputs, **kw)

    sweep, results = _sweep(monkeypatch, failing)
    at_three = [r for r in sweep if r["q"] == 3]
    assert len(at_three) == 1 and not at_three[0]["feasible"] and at_three[0]["n_program_pairs"] == 0
    assert not any(q == 3 for q, _ in results)


def test_a_search_with_no_design_at_any_size_raises_the_reason(monkeypatch):
    """Every size refused for want of a design within the constraints: the fit raises that refusal, as the plain
    sweep does."""
    from mlsynth.utils.pangeo_helpers.structures import PangeoNoDesignError

    def refusing(inputs, **kw):
        raise PangeoNoDesignError(f"no design at size {kw['max_supergeo_size']}, floor {kw['min_pairs']}")

    with pytest.raises(PangeoNoDesignError, match="no design at size"):
        _sweep(monkeypatch, refusing)


# ------------------------------------------------------------------------------------------------- the pool reused

def _arm(seed=11, n=10, T=16):
    return np.arange(n), _panel(seed, n)[:, :T]


def _splits(chosen):
    """A design ``solve_exact`` returns, as its groups' two halves in a fixed order."""
    return sorted((tuple(int(u) for u in c["side_a"]), tuple(int(u) for u in c["side_b"])) for c in chosen)


def _never(*a, **k):
    raise AssertionError("scored again")


def test_smoke_groups_kept_are_the_groups_solved(monkeypatch):
    idx, Y = _arm()
    fresh = columns.solve_exact(idx, Y, 2, min_pairs=4)
    pools = {}
    first, d_first = columns.solve_exact(idx, Y, 2, min_pairs=1, pools=pools)
    assert list(pools) == [tuple(range(10))] and isinstance(pools[tuple(range(10))], columns.ColumnPool)
    kept = pools[tuple(range(10))]
    monkeypatch.setattr(columns, "score_columns", _never)
    chosen, diag = columns.solve_exact(idx, Y, 2, min_pairs=4, pools=pools)
    assert pools[tuple(range(10))] is kept
    assert _splits(chosen) == _splits(fresh[0])
    assert diag["objective_value"] == fresh[1]["objective_value"]
    assert diag["columns_scored"] == len(kept) == d_first["columns_scored"]
    assert d_first["score_seconds"] > 0.0 and diag["score_seconds"] == 0.0


def test_no_dict_keeps_nothing_and_scores_at_every_call(monkeypatch):
    idx, Y = _arm()
    calls = []
    scored = columns.score_columns
    monkeypatch.setattr(columns, "score_columns", lambda *a, **k: calls.append(1) or scored(*a, **k))
    for floor in (1, 4):
        _, diag = columns.solve_exact(idx, Y, 2, min_pairs=floor)
        assert diag["score_seconds"] > 0.0
    assert len(calls) == 2


def test_the_key_is_the_units_in_the_order_given():
    assert columns._pool_key(np.array([3, 1, 2])) == (3, 1, 2)
    assert columns._pool_key([np.int64(5), 7]) == (5, 7)
    assert all(type(u) is int for u in columns._pool_key(np.arange(4, dtype=np.int32)))
    idx, Y = _arm()
    pools = {}
    columns.solve_exact(idx[::-1], Y, 2, pools=pools)
    columns.solve_exact(idx[:8], Y, 2, pools=pools)
    assert set(pools) == {tuple(range(9, -1, -1)), tuple(range(8))}


@given(seed=st.integers(0, 10_000), n=st.integers(8, 11), q=st.integers(2, 3),
       floors=st.lists(st.integers(1, 5), min_size=1, max_size=4))
@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_one_dict_serves_any_sequence_of_floors_and_its_groups_stay_as_scored(seed, n, q, floors):
    """Solves in sequence through one dict give what fresh solves give, floor by floor, and the groups kept are the
    ones first scored, to the bit."""
    idx, Y = np.arange(n), _panel(seed, n)[:, :12]
    pools, before = {}, None
    for floor in floors:
        if floor > n // 2:
            continue
        shared, d_shared = columns.solve_exact(idx, Y, q, min_pairs=floor, pools=pools)
        fresh, d_fresh = columns.solve_exact(idx, Y, q, min_pairs=floor)
        assert _splits(shared) == _splits(fresh)
        assert d_shared["objective_value"] == d_fresh["objective_value"]
        assert d_shared["dual_bound"] == d_fresh["dual_bound"]
        pool = pools[tuple(range(n))]
        now = {name: getattr(pool, name) for name in ("unit_indices", "members", "cost", "side_a", "cost_lo",
                                                      "cost_up")}
        if before is None:
            kept, before = pool, {name: arr.copy() for name, arr in now.items()}
        assert pool is kept and len(pools) == 1
        for name, arr in before.items():
            assert now[name].dtype == arr.dtype and now[name].shape == arr.shape
            assert now[name].tobytes() == arr.tobytes()


def test_groups_kept_for_other_markets_are_refused():
    idx, Y = _arm()
    pools = {}
    columns.solve_exact(idx[:8], Y, 2, pools=pools)
    planted = {tuple(range(10)): pools[tuple(range(8))]}
    with pytest.raises(MlsynthConfigError, match="pools holds, for these 10 units, groups scored over 8 other"):
        columns.solve_exact(idx, Y, 2, pools=planted)


def test_groups_kept_at_another_width_are_refused():
    """One dict serves one ``max_size``: reused at another, the solve refuses instead of solving the wrong groups."""
    idx, Y = _arm()
    pools = {}
    columns.solve_exact(idx, Y, 3, pools=pools)
    with pytest.raises(MlsynthConfigError, match="pools holds groups of up to 6 units, and max_size=2 over 10"):
        columns.solve_exact(idx, Y, 2, pools=pools)


@pytest.mark.parametrize("value", [[1, 2, 3], "pool", 7])
def test_an_entry_that_is_not_scored_groups_is_refused(value):
    idx, Y = _arm()
    with pytest.raises(MlsynthConfigError, match="pools holds .* not the ColumnPool"):
        columns.solve_exact(idx, Y, 2, pools={tuple(range(10)): value})


@pytest.mark.parametrize("value", [[], "pools", 7, ()])
def test_pools_that_is_not_a_dict_is_refused(value):
    idx, Y = _arm()
    with pytest.raises(MlsynthConfigError, match="pools must be a dict or None"):
        columns.solve_exact(idx, Y, 2, pools=value)


def test_an_arm_smaller_than_a_full_group_reads_its_kept_groups(monkeypatch):
    """Five markets at ``max_size=3``: the groups are of up to five markets, not six, and the kept ones are read."""
    idx, Y = np.arange(5), _panel(3, 5)[:, :12]
    pools = {}
    first, _ = columns.solve_exact(idx, Y, 3, pools=pools)
    assert pools[tuple(range(5))].members.shape[1] == 5
    monkeypatch.setattr(columns, "score_columns", _never)
    again, diag = columns.solve_exact(idx, Y, 3, pools=pools)
    assert _splits(again) == _splits(first) and diag["score_seconds"] == 0.0


def test_an_empty_entry_is_scored_over():
    """A None under the key is no entry: the groups are scored and stored."""
    idx, Y = _arm()
    pools = {tuple(range(10)): None}
    columns.solve_exact(idx, Y, 2, pools=pools)
    assert isinstance(pools[tuple(range(10))], columns.ColumnPool)


def _sweep_inputs(monkeypatch, Y, **cfg):
    """The inputs and the keyword arguments a fit's sweep designs with."""
    captured = {}
    sweep_designs = pipeline._sweep_designs

    def capture(inputs, **kw):
        captured["inputs"], captured["kw"] = inputs, kw
        return sweep_designs(inputs, **kw)

    monkeypatch.setattr(pipeline, "_sweep_designs", capture)
    _fit(Y, **cfg)
    monkeypatch.undo()
    return captured["inputs"], dict(captured["kw"]["run_kwargs"])


def test_the_call_that_scores_the_groups_reports_their_time(monkeypatch):
    """The design whose call scored the groups carries the scoring time; a design on the same pool reports 0."""
    inputs, run_kwargs = _sweep_inputs(monkeypatch, _panel(1, 14))
    pools = {}
    kw = dict(run_kwargs, max_supergeo_size=2, compute_power=True, compute_q_sweep=False, pools=pools)
    first = pipeline.run_pangeo(inputs, **dict(kw, min_pairs=1))
    second = pipeline.run_pangeo(inputs, **dict(kw, min_pairs=6))
    assert first.metadata["solver_diagnostics"]["A"]["score_seconds"] > 0.0
    assert second.metadata["solver_diagnostics"]["A"]["score_seconds"] == 0.0


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_the_pipeline_refuses_a_search_flag_that_is_not_a_bool(monkeypatch, value):
    inputs, run_kwargs = _sweep_inputs(monkeypatch, _panel(1, 14))
    with pytest.raises(MlsynthConfigError, match="q_pair_search must be True or False"):
        pipeline.run_pangeo(inputs, **run_kwargs, q_pair_search=value)


def test_the_pipeline_refuses_the_search_with_a_size_given(monkeypatch):
    inputs, run_kwargs = _sweep_inputs(monkeypatch, _panel(1, 14))
    with pytest.raises(MlsynthConfigError, match="max_supergeo_size=2 names the size"):
        pipeline.run_pangeo(inputs, **run_kwargs, max_supergeo_size=2, q_pair_search=True)
    assert pipeline.run_pangeo(inputs, **run_kwargs, max_supergeo_size=2, q_pair_search=False) is not None


def test_the_pipeline_refuses_the_search_with_automatic_strata(monkeypatch):
    inputs, run_kwargs = _sweep_inputs(monkeypatch, _panel(1, 14))
    with pytest.raises(MlsynthConfigError, match="q_pair_search raises a floor(.|\n)*max_stratum_size=8"):
        pipeline.run_pangeo(inputs, **dict(run_kwargs, max_stratum_size=8), q_pair_search=True)


def test_the_pipeline_refuses_the_search_with_strata(monkeypatch):
    Y = _panel(1, 16)
    cfg = _cfg(Y, strata="region")
    cfg["df"]["region"] = np.repeat(["n", "s"] * 8, Y.shape[1])
    captured = {}
    sweep_designs = pipeline._sweep_designs

    def capture(inputs, **kw):
        captured["inputs"], captured["kw"] = inputs, kw
        return sweep_designs(inputs, **kw)

    monkeypatch.setattr(pipeline, "_sweep_designs", capture)
    PANGEO(cfg).fit()
    monkeypatch.undo()
    assert captured["inputs"].cells
    with pytest.raises(MlsynthConfigError, match="q_pair_search raises a floor(.|\n)*with strata"):
        pipeline.run_pangeo(captured["inputs"], **captured["kw"]["run_kwargs"], q_pair_search=True)


def test_the_pipeline_fills_and_reads_the_pools_it_is_given(monkeypatch):
    """``run_pangeo(pools=...)``: the first design of an arm scores its groups into the dict, and a later one at
    another floor reads them; the designs are those of runs with no dict."""
    inputs, run_kwargs = _sweep_inputs(monkeypatch, _panel(1, 14))
    pools = {}
    kw = dict(run_kwargs, max_supergeo_size=2, compute_power=True, compute_q_sweep=False)
    first = pipeline.run_pangeo(inputs, **dict(kw, min_pairs=1), pools=pools)
    assert len(pools) == 1 and all(isinstance(p, columns.ColumnPool) for p in pools.values())
    held = next(iter(pools.values()))
    monkeypatch.setattr(columns, "score_columns", _never)
    second = pipeline.run_pangeo(inputs, **dict(kw, min_pairs=6), pools=pools)
    assert next(iter(pools.values())) is held
    monkeypatch.undo()
    assert _groups(first) == _groups(pipeline.run_pangeo(inputs, **dict(kw, min_pairs=1)))
    assert _groups(second) == _groups(pipeline.run_pangeo(inputs, **dict(kw, min_pairs=6)))
