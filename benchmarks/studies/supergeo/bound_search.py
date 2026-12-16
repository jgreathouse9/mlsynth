"""A harness for searching for lower bounds on PANGEO's exact design cost that beat the root LP.

PANGEO's exact path solves a set-partitioning problem: cover an arm's n markets by groups of 2 to 2Q markets, at
least k of them, each group costing the level-removed squared gap of its best split (``columns.score_columns``).
The root LP bound L (``columns.root_lp``) leaves a gap of 1 to 26% on the bench arms, and the proof's tree grows
12 to 14 times for each point of that gap (PANGEO_ROADMAP.md, phase 3b), so a bound that closes part of it is the
change that moves which panels prove (phase 3c, "After the flag").

A candidate is a function ``bound(inst) -> float`` of an :class:`Instance`. It is scored in two steps.

1. Validity, on small panels whose optimum is known by brute force (:func:`small_instance`; a bitmask dynamic
   program over every exact cover). Each group's exact cost lies in [cost_lo, cost_up] (rigorous, from the
   scorer's error bounds), so the exact optimum lies in [opt_lo, opt_up], the least cover sums of the two.
   :func:`check` calls a bound ``"invalid"`` when it exceeds opt_up (it is above a design's exact cost: wrong for
   certain), ``"suspect"`` when it lies in (opt_lo, opt_up] (inside the rounding band, where the exact optimum
   could sit either side), and ``"valid"`` otherwise. NaN is invalid. One invalid instance fails the candidate.
2. Strength and cost, on bench instances (:func:`bench_instance`): the share of the root gap closed,
   (bound - L) / (opt - L), with opt the proved optimum's upper bound, and the seconds the candidate took.

A candidate that passes validity is not thereby proved: the gate can only refute. A bound that is to enter the
library still needs its proof, and a per-instance certificate the solver can check in exact arithmetic.

A bench arm's optimum takes a completed proof, so it is committed: one row an arm in
``bound_search_bench.parquet`` (:func:`record`: the optimum's bracket, the group count, the root bound and the
duals). The per-group columns rebuild in seconds and are cached locally under ``bound_search_results/``
(gitignored) when ``BOUND_SEARCH_CACHE`` asks for it, and :func:`restore` refuses a record the current scorer or LP no longer reproduces.

python -m benchmarks.studies.supergeo.bound_search build            # prove each bench arm, write the records
python -m benchmarks.studies.supergeo.bound_search score <file.py>  # score the file's bound(inst)
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import math
import os
import sys
import time
from dataclasses import dataclass, fields
from typing import Callable, List, Optional, Sequence

import numpy as np

from mlsynth.utils.pangeo_helpers import columns

HERE = os.path.dirname(os.path.abspath(__file__))
#: The local per-group cache, off unless BOUND_SEARCH_CACHE names a directory: all thirteen arms load in 13 s from
#: their records alone (scoring only; the records' duals stand in for the root LP) and in 7 s from a 358 MB cache.
CACHE = os.environ.get("BOUND_SEARCH_CACHE") or None

#: Panel kinds of the small instances: the seasonal generator's random-walk and AR(1) factors, i.i.d. noise, and
#: a large shared level with small differences (the ill-conditioned case of CLAUDE.md's invariant 9).
KINDS = ("rw", "ar1", "iid", "level")

#: The bench arms: the twelve of phase 3c plus 20 markets at Q = 4. ``seasonal:<n>:<factor>[:<Q>]`` is
#: make_seasonal_sales_panel at seed 0, T = 60, its first 42 periods; ``geolift:<window>[:<Q>]`` aa_study's GeoLift
#: panel, first 60 periods (as prune_study/e2e_root.py builds them).
BENCH = ("seasonal:40:rw", "geolift:4", "geolift:6", "geolift:5", "geolift:15", "seasonal:60:ar1",
         "seasonal:60:rw", "seasonal:32:rw:3", "seasonal:36:rw:3", "geolift:4:3", "seasonal:40:rw:3",
         "seasonal:40:ar1:3", "seasonal:20:rw:4")


@dataclass(frozen=True)
class Instance:
    """One arm's design problem, with the root LP and the optimum's rigorous bracket.

    name, n, Q, k : the arm, its markets, the largest half and the fewest groups a design may have.
    A : (n, T) the markets' paths with each path's mean removed (the scorer's centred data).
    members : (N, 2Q) each group's positions in the arm, ascending, padded with -1; N = every group.
    cost, cost_lo, cost_up : each group's best-split cost and rigorous bounds on its exact cost.
    side_a : each group's chosen split, a bit mask over its positions (bit p: position p in half A).
    pi, sigma, root_bound, lp_value, reduced_costs : the root LP's duals, its rigorous Lagrangian bound L, its LP
        value (not rigorous) and rigorous lower bounds on each group's reduced cost at those duals.
    opt_lo, opt_up : the exact optimum lies in [opt_lo, opt_up] (brute force, or a completed proof).
    """

    name: str
    n: int
    Q: int
    k: int
    A: np.ndarray
    members: np.ndarray
    cost: np.ndarray
    cost_lo: np.ndarray
    cost_up: np.ndarray
    side_a: np.ndarray
    pi: np.ndarray
    sigma: float
    root_bound: float
    lp_value: float
    reduced_costs: np.ndarray
    opt_lo: float
    opt_up: float


def _panel(n: int, kind: str, seed: int, T: int = 24) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind in ("rw", "ar1"):
        from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, prepare_pangeo_inputs
        df = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=T, seed=seed, factor=kind,
                                       season_period=max(T // 2, 2))
        inp = prepare_pangeo_inputs(df=df, outcome="sales", arm="arm", unitid="unit", time="time")
        return np.asarray(inp.Y, dtype=float)[np.asarray(inp.arm_units["A"])]
    if kind == "iid":
        return rng.normal(size=(n, T))
    if kind == "level":                    # a shared factor at 1e6 and differences at 1e-3 of it
        common = 1e6 * (1.0 + 0.1 * rng.normal(size=T).cumsum())
        return common[None, :] * (1.0 + 1e-3 * rng.normal(size=(n, 1))) + rng.normal(size=(n, T))
    raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")


def _brute(members: np.ndarray, cost: np.ndarray, n: int, k: int) -> float:
    """The least sum of ``cost`` over exact covers of range(n) by the rows of ``members`` with at least k groups:
    a dynamic program over bit masks of covered units, the lowest uncovered unit's group placed next, the group
    count capped at k. O(2^n k groups)."""
    full = (1 << n) - 1
    by_low: List[List[tuple]] = [[] for _ in range(n)]
    for row, c in zip(members, cost):
        pos = [int(x) for x in row if x >= 0]
        mask = 0
        for p in pos:
            mask |= 1 << p
        by_low[min(pos)].append((mask, float(c)))
    INF = math.inf
    best = [[INF] * (k + 1) for _ in range(full + 1)]
    best[0][0] = 0.0
    for mask in range(full + 1):
        row = best[mask]
        if all(v == INF for v in row) or mask == full:
            continue
        low = (~mask & full & -(~mask & full)).bit_length() - 1
        for g, c in by_low[low]:
            if g & mask:
                continue
            nxt = best[mask | g]
            for j in range(k + 1):
                if row[j] < INF:
                    j2 = min(k, j + 1)
                    v = row[j] + c
                    if v < nxt[j2]:
                        nxt[j2] = v
    return best[full][k]


def _instance(name: str, Y: np.ndarray, Q: int, min_pairs: int, opt=None) -> Instance:
    n = Y.shape[0]
    k = columns.min_groups(n, Q, min_pairs)
    pool = columns.score_columns(np.arange(n), Y, Q)
    root = columns.root_lp(pool, k)
    if opt is None:
        opt = (_brute(pool.members, pool.cost_lo, n, k), _brute(pool.members, pool.cost_up, n, k))
    A = np.asarray(Y, dtype=float) - np.asarray(Y, dtype=float).mean(axis=1)[:, None]
    return Instance(name, n, Q, k, A, pool.members, pool.cost, pool.cost_lo, pool.cost_up, pool.side_a,
                    np.asarray(root.pi, float), float(root.sigma), float(root.bound), float(root.lp_value),
                    np.asarray(root.reduced_costs, float), float(opt[0]), float(opt[1]))


def small_instance(n: int, Q: int, kind: str, seed: int, min_pairs: int = 1) -> Instance:
    """A small arm (n at most 14) with its optimum bracketed by brute force."""
    if n > 14:
        raise ValueError("the brute force runs over 2^n masks; n must be at most 14")
    return _instance(f"small:{n}:{Q}:{kind}:{seed}:{min_pairs}", _panel(n, kind, seed), Q, min_pairs)


def small_suite(count: int = 200, seed: int = 0) -> List[Instance]:
    """``count`` small instances over n in 6..12, Q in 2..3, every kind, min_pairs 1 or a binding value."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(count):
        n = int(rng.integers(6, 13))
        Q = int(rng.integers(2, 4))
        kind = KINDS[i % len(KINDS)]
        mp = 1 if rng.random() < 0.7 else int(rng.integers(2, n // 2 + 1))
        out.append(small_instance(n, Q, kind, int(rng.integers(0, 2**31)), mp))
    return out


def _bench_panel(arm: str):
    kind = arm.split(":")
    if kind[0] == "seasonal":
        from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, prepare_pangeo_inputs
        Q = int(kind[3]) if len(kind) > 3 else 2
        df = make_seasonal_sales_panel(units_per_arm=int(kind[1]), arms=("A",), T=60, seed=0, factor=kind[2])
        inp = prepare_pangeo_inputs(df=df, outcome="sales", arm="arm", unitid="unit", time="time")
        return np.asarray(inp.Y, dtype=float)[np.asarray(inp.arm_units["A"])][:, :42], Q
    from benchmarks.studies.supergeo import aa_study as aa
    Q = int(kind[2]) if len(kind) > 2 else 2
    return np.asarray(aa.study_panel("geolift", int(kind[1])), dtype=float)[:, :60], Q


class StaleRecord(RuntimeError):
    """A stored bench record the current code no longer reproduces: its pool or root LP changed."""


#: The committed bench records (one row an arm: the scalars and duals; :func:`record`).
RECORDS = os.path.join(HERE, "bound_search_bench.parquet")


def enumerate_members(n: int, Q: int) -> np.ndarray:
    """Every group of 2 to min(2Q, n) of range(n), by size and then in lexicographic order, the order of
    ``columns.column_index`` and of a complete pool's rows, padded with -1 to width min(2Q, n)."""
    width = min(2 * Q, n)
    out = np.full((columns.count_columns(n, Q), width), -1, dtype=np.int64)
    row = 0
    for m in range(2, width + 1):
        block = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(n), m)),
                            dtype=np.int64, count=math.comb(n, m) * m).reshape(-1, m)
        out[row:row + block.shape[0], :m] = block
        row += block.shape[0]
    return out


def record(inst: Instance, Y: np.ndarray) -> dict:
    """The scalars and duals that pin an instance: everything :func:`restore` cannot recompute in seconds (the
    optimum's bracket, from a completed proof or the brute force) and what it checks the recomputation against
    (the group count, the root bound, the duals)."""
    return dict(name=inst.name, n=inst.n, Q=inst.Q, k=inst.k, T=int(np.asarray(Y).shape[1]),
                groups=int(len(inst.cost)), root_bound=inst.root_bound, lp_value=inst.lp_value,
                sigma=inst.sigma, pi=np.asarray(inst.pi, dtype=float), opt_lo=inst.opt_lo, opt_up=inst.opt_up)


def _cache_path(cache_dir: str, name: str) -> str:
    return os.path.join(cache_dir, name.replace(":", "_") + ".parquet")


def restore(rec: dict, Y: np.ndarray, cache_dir: Optional[str] = CACHE) -> Instance:
    """The instance of ``rec`` on the panel ``Y``. The per-group columns come from the local cache when it holds
    them (parquet, float64 bit for bit, no members: :func:`enumerate_members`), else from ``columns.score_columns``,
    and are then cached; ``cache_dir`` None caches nothing. The root LP is not solved again: the record's duals give
    the bound and the reduced costs (``columns.lagrangian_bound``). Either way the root bound is recomputed at the record's duals and
    must equal the record's bit for bit, and the group count must match: otherwise :class:`StaleRecord`, naming
    the field, since the scorer or the LP has changed since the record was made."""
    import pandas as pd

    n, Q, k = int(rec["n"]), int(rec["Q"]), int(rec["k"])
    path = None if cache_dir is None else _cache_path(cache_dir, rec["name"])
    pi, sigma = np.asarray(rec["pi"], dtype=float), float(rec["sigma"])
    if path is not None and os.path.exists(path):
        df = pd.read_parquet(path)
        pool = columns.ColumnPool(np.arange(n), enumerate_members(n, Q), df["cost"].to_numpy(),
                                  df["side_a"].to_numpy(), True, df["cost_lo"].to_numpy(), df["cost_up"].to_numpy())
    else:
        pool = columns.score_columns(np.arange(n), Y, Q)
        if path is not None and len(pool) == int(rec["groups"]):
            os.makedirs(cache_dir, exist_ok=True)
            pd.DataFrame(dict(cost=pool.cost, cost_lo=pool.cost_lo, cost_up=pool.cost_up,
                              side_a=pool.side_a)).to_parquet(path, compression="zstd", index=False)
    if len(pool) != int(rec["groups"]):
        raise StaleRecord(f"{rec['name']}: groups {len(pool)} against the record's {rec['groups']}")
    bound, rc = columns.lagrangian_bound(pool, pi, sigma, k)
    if bound != float(rec["root_bound"]):
        raise StaleRecord(f"{rec['name']}: root_bound {bound!r} at the record's duals against {rec['root_bound']!r}")
    A = np.asarray(Y, dtype=float) - np.asarray(Y, dtype=float).mean(axis=1)[:, None]
    return Instance(rec["name"], n, Q, k, A, pool.members, pool.cost, pool.cost_lo, pool.cost_up, pool.side_a, pi,
                    sigma, bound, float(rec["lp_value"]), np.asarray(rc, dtype=float), float(rec["opt_lo"]),
                    float(rec["opt_up"]))


def write_records(recs: Sequence[dict], path: str = RECORDS) -> None:
    import pandas as pd
    df = pd.DataFrame([{**r, "pi": list(map(float, r["pi"]))} for r in recs])
    df.to_parquet(path, compression="zstd", index=False)


def read_records(path: str = RECORDS) -> dict:
    import pandas as pd
    out = {}
    for r in pd.read_parquet(path).to_dict("records"):
        r["pi"] = np.asarray(r["pi"], dtype=float)
        out[r["name"]] = r
    return out


def build_bench(arms: Sequence[str] = BENCH) -> List[dict]:
    """A record of each arm, its optimum from a completed proof (``columns.solve_exact`` with its defaults);
    raises when a proof does not complete."""
    recs = []
    for arm in arms:
        Y, Q = _bench_panel(arm)
        _, d = columns.solve_exact(np.arange(Y.shape[0]), Y, Q)
        if d.get("status") != "optimal":
            raise RuntimeError(f"{arm}: the proof did not complete ({d.get('status')}); no optimum to score against")
        inst = _instance(arm, Y, Q, 1, opt=(float(d["dual_bound"]), float(d["objective_upper"])))
        recs.append(record(inst, Y))
    return recs


def bench_instance(arm: str, records: Optional[dict] = None, cache_dir: Optional[str] = CACHE) -> Instance:
    """A bench arm from its committed record (:data:`RECORDS`), the per-group columns from the local cache or
    rebuilt."""
    recs = read_records() if records is None else records
    Y, _ = _bench_panel(arm)
    return restore(recs[arm], Y, cache_dir)


def check(inst: Instance, value: float) -> str:
    """``"invalid"`` when ``value`` exceeds opt_up or is NaN, ``"suspect"`` in (opt_lo, opt_up], else
    ``"valid"``."""
    v = float(value)
    if math.isnan(v) or v > inst.opt_up:
        return "invalid"
    if v > inst.opt_lo:
        return "suspect"
    return "valid"


def evaluate(bound: Callable[[Instance], float], small: Sequence[Instance], bench: Sequence[Instance]) -> dict:
    """Run ``bound`` on every instance. Returns counts of invalid, suspect and raising small instances, and per
    bench instance its value, the share of the root gap closed, its own validity and seconds. ``valid`` is True only
    when no instance was invalid and none raised. A candidate's exception is counted and its first message kept."""
    out = dict(invalid=0, suspect=0, errors=0, first_error=None, first_invalid=None, bench=[])

    def run(inst):
        try:
            t = time.perf_counter()
            v = float(bound(inst))
            return v, time.perf_counter() - t
        except Exception as e:                       # a candidate's failure is a result, reported below
            out["errors"] += 1
            if out["first_error"] is None:
                out["first_error"] = f"{inst.name}: {type(e).__name__}: {e}"
            return None, None

    for inst in small:
        v, _ = run(inst)
        if v is None:
            continue
        c = check(inst, v)
        if c == "invalid":
            out["invalid"] += 1
            if out["first_invalid"] is None:
                out["first_invalid"] = dict(instance=inst.name, value=v, opt_lo=inst.opt_lo, opt_up=inst.opt_up)
        elif c == "suspect":
            out["suspect"] += 1
    for inst in bench:
        v, s = run(inst)
        if v is None:
            out["bench"].append(dict(arm=inst.name, value=None))
            continue
        span = inst.opt_up - inst.root_bound
        out["bench"].append(dict(arm=inst.name, value=v, check=check(inst, v), seconds=s,
                                 root_gap=span / inst.opt_up if inst.opt_up else 0.0,
                                 closed=(v - inst.root_bound) / span if span > 0 else 0.0))
        if out["bench"][-1]["check"] == "invalid":
            out["invalid"] += 1
    out["valid"] = out["invalid"] == 0 and out["errors"] == 0
    return out


def load_candidate(path: str) -> Callable[[Instance], float]:
    spec = importlib.util.spec_from_file_location("candidate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.bound


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "build":
        t = time.perf_counter()
        recs = build_bench(argv[1:] or BENCH)
        write_records(recs)
        for r in recs:
            print(json.dumps(dict(arm=r["name"], groups=r["groups"], root_bound=r["root_bound"], opt_up=r["opt_up"],
                                  root_gap=(r["opt_up"] - r["root_bound"]) / r["opt_up"])), flush=True)
        print(f"{time.perf_counter() - t:.1f} s", flush=True)
        return 0
    if argv and argv[0] == "score":
        bound = load_candidate(argv[1])
        small = small_suite(int(os.environ.get("BOUND_SMALL", "200")))
        recs = read_records()
        bench = [bench_instance(a, recs) for a in BENCH]
        print(json.dumps(evaluate(bound, small, bench), indent=1, default=float))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
