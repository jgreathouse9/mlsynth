"""Cross-validation: PANGEO's certified optima against independent solvers on a public panel.

PANGEO designs an arm as a partition of its markets into supergeo pairs, the design of
Chen, Doudchenko, Jiang, Stein and Ying (arXiv:2301.12044v1, section 2, eq. (3), p. 8),
with its own cost: every group of 2 to 2Q markets that splits into two halves of at
most Q markets is scored at its best split by the level-removed residual sum of
squares of the halves' gap over the estimation window, and the design is the exact
cover of the arm by such groups of least total cost (docs/pangeo.rst, "The exact
set-partitioning search"). The search returns either a design it proved optimal or,
when its node budgets run out, the best design it found with a certified gap: a lower
bound on the optimum (``MipSolveReport.dual_bound``) and the design's distance above
it (``proven_gap``). Both are claims about every exact cover of the arm, and this case
checks them against solvers that share no code with PANGEO.

The panel is GeoLift's example market data (``basedata/geolift_market_data.csv``):
40 US cities, 90 days from 2021-01-01, outcome ``Y``. PANGEO runs at its defaults
(``frac_E = 0.7``, so the estimation window is the first 63 days, 2021-01-01 to
2021-03-04). Subsets are the first n cities in alphabetical order. The references:

1. Enumeration, with no solver. Every group is scored by the case's own two-pass
   residual (centred rows, the gap of the halves' means, its mean removed, the
   squares summed), and the optimum over every exact cover is found by dynamic
   programming over the subsets of markets left to cover. The first 12 cities,
   Q = 2 (781 groups) and Q = 3 (2,497 groups).
2. A mixed-integer program, live. The same scores and the exact-cover program
   solved by ``scipy.optimize.milp`` (HiGHS) at a relative gap of 0, with the
   costs multiplied by a power of two that puts the largest in [2^29, 2^30) so
   HiGHS's absolute tolerances sit far below a cost difference. Pairs (Q = 1) on
   all 40 cities (780 pairs), on the first 39 (one city left out: a slack per
   city and exactly one slack taken), and Q = 2 on the first 30 (31,900 groups).
3. The same program on all 40 cities at Q = 2 (102,050 groups), pinned: HiGHS
   proved 37,694,640.45238095 at a gap of 0 in 109 s and, solving it again, 117 s,
   too long for every run. ``python -m benchmarks.cases.pangeo_certificate --slow``,
   from the repository's root, solves it again.

Each of PANGEO's runs at the defaults must report a proof (``search ==
"proved"`` from the search, ``proved_optimal`` from the pairs' matching) and a
design whose cost equals the reference's optimum to 1e-9, relative. Each pair's
reported cost must equal the reference's best split of its group, and the halves
PANGEO returns, scored by the case, must cost the same, so they are a best split.
Two more runs stop the search early
(``search_node_limit=1``, ``popmusic_node_limit=0``, ``certify_node_limit=1``),
on the first 30 cities and on all 40, and must return a certified gap whose
bound lies at or below the reference's optimum and whose design lies at or
above it, within the gap. On all 40 cities that run returns a design 5.5% above
the optimum, certified within 6.2%, and on 30 the optimum itself, certified
within 0.43%.

Measured on one 4-core machine with nothing else running (scipy 1.18.1, numba 0.68.1):
every optimum agrees to 4.4e-16 relative, every pair's reported cost to 6.7e-16, and
every design a reference returns is PANGEO's, down to the city left out of 39 (Salt
Lake City). PANGEO designs and proves the 40-city Q = 2 arm in 1.2 s (201,993 nodes)
and the 30-city arm in 0.11 s (5,917 nodes), against 117 s and 14 s for HiGHS on the
same groups.
"""
from __future__ import annotations

import argparse
import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.compare import BenchmarkSkipped

_ROOT = Path(__file__).resolve().parents[2]
_DATA = _ROOT / "basedata" / "geolift_market_data.csv"
_N_ESTIMATION = 63
#: The early stop: one node for the proof and one for the certify rounds, none for POPMUSIC. The search for the design
#: the proof starts from keeps its own cap (``cover.START_NODE_LIMIT``, 200,000 nodes).
_EARLY = dict(search_node_limit=1, popmusic_node_limit=0, certify_node_limit=1)
#: All 40 cities at Q = 2: HiGHS through scipy.optimize.milp at a relative gap of 0 (status 0, gap 0.0,
#: dual bound 37694640.452380836), 108.8 s on 4 cores; ``reference_slow()`` gave the same value again in 117.4 s.
PINNED_Q2_N40 = 37694640.45238095
_cache: dict = {}


def _panel() -> pd.DataFrame:
    if "panel" not in _cache:
        d = pd.read_csv(_DATA, parse_dates=["date"])
        d["arm"] = "A"
        _cache["panel"] = d
    return _cache["panel"]


def _cities(n: int) -> list:
    return sorted(_panel().location.unique())[:n]


def _paths(n: int) -> np.ndarray:
    """The first n cities' estimation-window paths, in alphabetical order (rows)."""
    d = _panel()
    Y = d.pivot(index="location", columns="date", values="Y").loc[_cities(n)].to_numpy(float)
    return Y[:, :_N_ESTIMATION]


def _fit(n: int, Q: int, early: bool = False):
    """PANGEO on the first n cities at Q, at its defaults or stopped early (``_EARLY``)."""
    key = ("fit", n, Q, early)
    if key not in _cache:
        from mlsynth import PANGEO
        d = _panel()
        d = d[d.location.isin(_cities(n))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # the early stop warns that its gap is certified, not proved
            res = PANGEO(dict(df=d, outcome="Y", arm="arm", unitid="location", time="date",
                              max_supergeo_size=Q, compute_power=False, display_graphs=False,
                              **(_EARLY if early else {}))).fit()
        if res.metadata["n_estimation"] != _N_ESTIMATION:  # pragma: no cover - defensive
            raise RuntimeError("PANGEO's estimation window is not the case's")
        _cache[key] = res
    return _cache[key]


def _splits(m: int, Q: int) -> list:
    """Every split of a group's positions 0..m-1 into two halves of 1 to Q, position 0 in the first, once each."""
    out = []
    for k in range(1, Q + 1):
        for rest in itertools.combinations(range(1, m), k - 1):
            a = (0,) + rest
            b = tuple(p for p in range(m) if p not in a)
            if 1 <= len(b) <= Q:
                out.append((list(a), list(b)))
    return out


def _score(X: np.ndarray, Q: int):
    """Every group of 2 to 2Q rows of X at its best split: the residual sum of squares of the halves' gap with its
    mean removed, from centred rows (two passes). Returns the groups (sorted tuples) and their costs."""
    key = ("score", X.shape[0], Q)
    if key not in _cache:
        Xc = X - X.mean(axis=1, keepdims=True)
        groups, costs = [], []
        for m in range(2, 2 * Q + 1):
            G = np.array(list(itertools.combinations(range(X.shape[0]), m)), dtype=np.int64)
            best = np.full(len(G), np.inf)
            for a, b in _splits(m, Q):
                r = Xc[G[:, a]].mean(axis=1) - Xc[G[:, b]].mean(axis=1)
                r = r - r.mean(axis=1, keepdims=True)
                best = np.minimum(best, np.einsum("ij,ij->i", r, r))
            groups.extend(map(tuple, G.tolist()))
            costs.append(best)
        _cache[key] = (groups, np.concatenate(costs))
    return _cache[key]


def _enumerate(groups: list, costs: np.ndarray, n: int):
    """The least-cost exact cover of n units by the groups, by dynamic programming over the units left: each set's
    best cover takes the group holding its lowest unit and the best cover of the rest. No solver."""
    by_low = [[] for _ in range(n)]
    for g, c in zip(groups, costs):
        by_low[g[0]].append((sum(1 << u for u in g), float(c), g))
    best = {0: (0.0, None, 0)}
    for mask in sorted(range(1, 1 << n), key=int.bit_count):
        low = (mask & -mask).bit_length() - 1
        top = None
        for gm, c, g in by_low[low]:
            if gm & ~mask or (mask ^ gm) not in best:
                continue
            v = c + best[mask ^ gm][0]
            if top is None or v < top[0]:
                top = (v, g, mask ^ gm)
        if top is not None:
            best[mask] = top
    value, design, mask = best[(1 << n) - 1][0], [], (1 << n) - 1
    while mask:
        _, g, mask = best[mask]
        design.append(g)
    return value, sorted(design)


def _milp(groups: list, costs: np.ndarray, n: int, leave_one_out: bool = False):
    """The least-cost exact cover by scipy.optimize.milp (HiGHS) at a relative gap of 0; with ``leave_one_out``,
    a slack per unit and exactly one slack taken (the market an odd pairs design leaves out). Returns the optimum,
    the design, the units left out and HiGHS's status."""
    from scipy import sparse
    from scipy.optimize import Bounds, LinearConstraint, milp

    rows = [u for g in groups for u in g]
    cols = [j for j, g in enumerate(groups) for _ in g]
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, len(groups)))
    c = np.asarray(costs, dtype=float)
    scale = 2.0 ** (30 - np.frexp(c.max())[1])        # exact: the largest cost lands in [2^29, 2^30)
    cons = []
    if leave_one_out:
        A = sparse.hstack([A, sparse.identity(n, format="csr")], format="csr")
        c = np.concatenate([c, np.zeros(n)])
        cons.append(LinearConstraint(np.concatenate([np.zeros(len(groups)), np.ones(n)])[None, :], 1, 1))
    cons.append(LinearConstraint(A, 1, 1))
    res = milp(c * scale, constraints=cons, integrality=np.ones(c.size), bounds=Bounds(0, 1),
               options=dict(mip_rel_gap=0.0))
    if res.x is None:  # pragma: no cover - defensive
        raise RuntimeError(f"HiGHS returned no design: {res.message}")
    x = res.x > 0.5
    design = sorted(groups[j] for j in np.flatnonzero(x[:len(groups)]))
    out = sorted(np.flatnonzero(x[len(groups):]).tolist())
    return float(np.asarray(costs, dtype=float)[x[:len(groups)]].sum()), design, out, int(res.status)


def _design(res, n: int):
    """PANGEO's design on the first n cities: each pair's group (sorted city positions), its reported cost and its
    halves (treated, control), and the positions left out."""
    pos = {u: i for i, u in enumerate(_cities(n))}
    arm = res.arm_designs["A"]
    pairs = [(tuple(sorted(pos[u] for u in p.treatment + p.control)), float(p.gap_variance),
              ([pos[u] for u in p.treatment], [pos[u] for u in p.control])) for p in arm.pairs]
    return sorted(pairs), sorted(pos[u] for u in arm.excluded_units)


def _split_cost(X: np.ndarray, a: list, b: list) -> float:
    """One split's cost, as ``_score`` computes it: the halves' gap from centred rows, its mean removed, squared."""
    Xc = X - X.mean(axis=1, keepdims=True)
    r = Xc[a].mean(axis=0) - Xc[b].mean(axis=0)
    r = r - r.mean()
    return float(r @ r)


def _proof(res) -> dict:
    """What PANGEO says it proved about an arm: the search's report for groups, the matching's for pairs."""
    rep = res.mip_reports.get("A")
    if rep is not None:
        return dict(proved=rep.search == "proved" and rep.status == "optimal", status=rep.status,
                    bound=rep.dual_bound, gap=rep.proven_gap, objective=rep.objective_value,
                    nodes=rep.search_nodes)
    d = res.metadata["solver_diagnostics"]["A"]
    return dict(proved=bool(d["proved_optimal"]) and d["path"] == "blossom_matching", status=d["status"],
                bound=None, gap=None, objective=float(d["objective_value"]), nodes=None)


def _checks() -> dict:
    """Every comparison the case makes, keyed by arm: PANGEO's cost and proof against the reference's optimum."""
    if "checks" in _cache:
        return _cache["checks"]
    from mlsynth.utils.pangeo_helpers import cover
    if not cover._NUMBA:
        raise BenchmarkSkipped("PANGEO's exact search needs numba (pip install mlsynth[fast])")
    rows = {}

    def record(name, n, Q, early, optimum, ref_design, ref_out, reference, status=0):
        res = _fit(n, Q, early)
        pairs, out = _design(res, n)
        X = _paths(n)
        groups, costs = _score(X, Q)
        cost_of = dict(zip(groups, costs))
        design = [g for g, _, _ in pairs]
        rows[name] = dict(
            n=n, Q=Q, early=early, reference=reference, optimum=optimum, reference_status=status,
            pangeo=res.arm_designs["A"].total_gap_variance,
            reference_cost_of_design=float(sum(cost_of[g] for g in design)),
            pair_cost_rel_err=max(abs(v / cost_of[g] - 1.0) for g, v, _ in pairs),
            halves_cost_rel_err=max(abs(_split_cost(X, a, b) / cost_of[g] - 1.0) for g, _, (a, b) in pairs),
            same_design=None if ref_design is None else (design == ref_design and out == ref_out), **_proof(res))

    for Q in (2, 3):
        groups, costs = _score(_paths(12), Q)
        v, design = _enumerate(groups, costs, 12)
        record(f"enumeration_q{Q}_n12", 12, Q, False, v, design, [], "enumeration")
    for n, Q in ((40, 1), (39, 1), (30, 2)):
        groups, costs = _score(_paths(n), Q)
        v, design, out, status = _milp(groups, costs, n, leave_one_out=n % 2 == 1)
        record(f"milp_q{Q}_n{n}", n, Q, False, v, design, out, "milp", status)
    record("pinned_q2_n40", 40, 2, False, PINNED_Q2_N40, None, [], "pinned milp")
    record("early_q2_n30", 30, 2, True, rows["milp_q2_n30"]["optimum"], None, [], "milp")
    record("early_q2_n40", 40, 2, True, PINNED_Q2_N40, None, [], "pinned milp")
    _cache["checks"] = rows
    return rows


def run() -> dict:
    rows = _checks()
    full = [r for r in rows.values() if not r["early"]]
    early = [r for r in rows.values() if r["early"]]
    bounded = [r for r in rows.values() if r["bound"] is not None]

    def rel(r):
        return abs(r["pangeo"] / r["optimum"] - 1.0)

    return {
        # the optimum: PANGEO's proved design against each reference
        "enumeration_q2_n12_rel_err": rel(rows["enumeration_q2_n12"]),
        "enumeration_q3_n12_rel_err": rel(rows["enumeration_q3_n12"]),
        "milp_q1_n40_rel_err": rel(rows["milp_q1_n40"]),
        "milp_q1_n39_rel_err": rel(rows["milp_q1_n39"]),
        "milp_q2_n30_rel_err": rel(rows["milp_q2_n30"]),
        "pinned_q2_n40_rel_err": rel(rows["pinned_q2_n40"]),
        "same_designs": float(all(r["same_design"] for r in full if r["same_design"] is not None)),
        "milp_statuses_optimal": float(all(r["reference_status"] == 0 for r in rows.values())),
        "proved_at_defaults": float(all(r["proved"] for r in full)),
        # the costs PANGEO reports and the halves it returns, against the reference's scores
        "max_pair_cost_rel_err": max(r["pair_cost_rel_err"] for r in rows.values()),
        "max_halves_cost_rel_err": max(r["halves_cost_rel_err"] for r in rows.values()),
        "max_design_cost_rel_err": max(abs(r["pangeo"] / r["reference_cost_of_design"] - 1.0)
                                       for r in rows.values()),
        # the certificate: every bound at or below the optimum, and the early stops' gaps
        "bounds_at_or_below_optimum": float(all(r["bound"] <= r["optimum"] * (1.0 + 1e-12) for r in bounded)),
        "early_stops_certified": float(all(r["status"] == "certified_gap" for r in early)),
        "early_designs_within_gap": float(all(
            r["optimum"] * (1.0 - 1e-12) <= r["pangeo"]
            and (r["pangeo"] - r["optimum"]) / r["pangeo"] <= r["gap"] + 1e-12 for r in early)),
        "max_gap_identity_err": max(abs((r["objective"] - r["bound"]) / r["objective"] - r["gap"])
                                    for r in bounded),
        # the optima themselves, so a change to the data or the scores shows
        "enumeration_q2_n12_optimum": rows["enumeration_q2_n12"]["optimum"],
        "enumeration_q3_n12_optimum": rows["enumeration_q3_n12"]["optimum"],
        "milp_q1_n40_optimum": rows["milp_q1_n40"]["optimum"],
        "milp_q1_n39_optimum": rows["milp_q1_n39"]["optimum"],
        "milp_q2_n30_optimum": rows["milp_q2_n30"]["optimum"],
    }


def comparison() -> dict:
    """PANGEO's cost on each arm against the reference's optimum."""
    rows = _checks()
    return {
        "rows": [{"quantity": f"{name} ({r['reference']})", "mlsynth": round(r["pangeo"], 6),
                  "reference": round(r["optimum"], 6)} for name, r in rows.items()],
        "mlsynth_call": {"estimator": "PANGEO", "config": {"max_supergeo_size": "1, 2 or 3",
                                                           "early stop": _EARLY}},
        "reference": {"impl": "dynamic programming over subsets (12 cities); scipy.optimize.milp (HiGHS) at "
                              "mip_rel_gap=0 on every group scored by the case",
                      "version": "scipy " + __import__("scipy").__version__},
    }


def reference_slow() -> dict:
    """The pinned optimum (all 40 cities, Q = 2) solved again by the mixed-integer program (about two minutes)."""
    groups, costs = _score(_paths(40), 2)
    v, design, _, status = _milp(groups, costs, 40)
    return {"optimum": v, "status": status, "pinned": PINNED_Q2_N40, "rel_err": v / PINNED_Q2_N40 - 1.0,
            "groups": len(groups)}


# Cross-validation: PANGEO's search against two solvers, written here, that share none of its code. Tolerances:
# - PANGEO's costs against a reference, relative: 1e-9. Both sides sum the same squares in double precision in
#   different orders, so they agree to a few units in the last place (6.7e-16 at most, measured). 1e-9 leaves six
#   orders of magnitude for a change of summation order or BLAS; a design other than the optimum misses by far
#   more (the early stop's 40-city design is 5.5% above it), and the designs are also compared group by group.
# - The flags: exact. Inside them, a bound or a design is compared with the reference's optimum with 1e-12
#   relative slack for the two scorers' rounding; the bounds PANGEO proves sit 2.6e-14 to 3.9e-14 below the
#   optimum, and the early stops' 0.43% and 1.05% below.
# - The gap identity, proven_gap = (objective - dual_bound) / objective: 1e-12 (3.9e-14 measured).
# - The optima themselves, to between 3e-11 and 3e-10 relative, so a change to the data file, the estimation
#   window or the scores shows here even if PANGEO and the references move together.
EXPECTED = {
    "enumeration_q2_n12_rel_err": (0.0, 1e-9),
    "enumeration_q3_n12_rel_err": (0.0, 1e-9),
    "milp_q1_n40_rel_err": (0.0, 1e-9),
    "milp_q1_n39_rel_err": (0.0, 1e-9),
    "milp_q2_n30_rel_err": (0.0, 1e-9),
    "pinned_q2_n40_rel_err": (0.0, 1e-9),
    "same_designs": (1.0, 0.0),
    "milp_statuses_optimal": (1.0, 0.0),
    "proved_at_defaults": (1.0, 0.0),
    "max_pair_cost_rel_err": (0.0, 1e-9),
    "max_halves_cost_rel_err": (0.0, 1e-9),
    "max_design_cost_rel_err": (0.0, 1e-9),
    "bounds_at_or_below_optimum": (1.0, 0.0),
    "early_stops_certified": (1.0, 0.0),
    "early_designs_within_gap": (1.0, 0.0),
    "max_gap_identity_err": (0.0, 1e-12),
    "enumeration_q2_n12_optimum": (9556695.214285716, 1e-3),
    "enumeration_q3_n12_optimum": (3574391.033509699, 1e-3),
    "milp_q1_n40_optimum": (344033120.8253968, 1e-2),
    "milp_q1_n39_optimum": (283876467.8730159, 1e-2),
    "milp_q2_n30_optimum": (29955638.420634925, 1e-3),
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slow", action="store_true", help="also solve the pinned arm again (about two minutes)")
    args = ap.parse_args()
    out = {name: dict(r) for name, r in _checks().items()}
    if args.slow:
        out["reference_slow"] = reference_slow()
    print(json.dumps(out, indent=1, default=str))
