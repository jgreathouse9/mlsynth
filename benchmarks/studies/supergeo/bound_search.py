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

Instances are cached under ``bound_search_results/`` (``.npz``), since a bench arm's pool, root LP and proved
optimum take seconds to minutes to build.

python -m benchmarks.studies.supergeo.bound_search build            # cache the bench instances
python -m benchmarks.studies.supergeo.bound_search score <file.py>  # score the file's bound(inst)
"""
from __future__ import annotations

import importlib.util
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
CACHE = os.path.join(HERE, "bound_search_results")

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


def bench_instance(arm: str, rebuild: bool = False) -> Instance:
    """A bench arm with the optimum bracketed by a completed proof (``columns.solve_exact`` with its defaults),
    cached under ``bound_search_results/``. Raises when the proof does not complete."""
    path = os.path.join(CACHE, arm.replace(":", "_") + ".npz")
    if os.path.exists(path) and not rebuild:
        z = np.load(path, allow_pickle=False)
        vals = {}
        for f in fields(Instance):
            v = z[f.name]
            vals[f.name] = v.item() if v.ndim == 0 else v
        vals["name"] = str(vals["name"])
        for f in ("n", "Q", "k"):
            vals[f] = int(vals[f])
        return Instance(**vals)
    Y, Q = _bench_panel(arm)
    _, d = columns.solve_exact(np.arange(Y.shape[0]), Y, Q)
    if d.get("status") != "optimal":
        raise RuntimeError(f"{arm}: the proof did not complete ({d.get('status')}); no optimum to score against")
    inst = _instance(arm, Y, Q, 1, opt=(float(d["dual_bound"]), float(d["objective_upper"])))
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(path, **{f.name: np.asarray(getattr(inst, f.name)) for f in fields(Instance)})
    return inst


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
        for arm in (argv[1:] or BENCH):
            t = time.perf_counter()
            inst = bench_instance(arm, rebuild=True)
            json.dump(dict(arm=arm, n=inst.n, Q=inst.Q, groups=len(inst.cost), root_bound=inst.root_bound,
                           opt_up=inst.opt_up, root_gap=(inst.opt_up - inst.root_bound) / inst.opt_up,
                           seconds=round(time.perf_counter() - t, 1)), sys.stdout)
            print(flush=True)
        return 0
    if argv and argv[0] == "score":
        bound = load_candidate(argv[1])
        small = small_suite(int(os.environ.get("BOUND_SMALL", "200")))
        bench = [bench_instance(a) for a in BENCH]
        print(json.dumps(evaluate(bound, small, bench), indent=1, default=float))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
