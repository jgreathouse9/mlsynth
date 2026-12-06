"""Designs that lose markets (PANGEO_ROADMAP.md, phase 8).

A design is fixed before the test, and markets can be lost during it. A two-stage model of this chooses a design
now and repairs it once the lost markets are known, by a stated rule, and a robust first stage is chosen against the
worst repaired outcome. This study measures what the repair costs on PANGEO's certified designs before any design
work is opened: for every single market and every pair of markets lost, the program MDE of what is left against the
MDE of the whole design.

The MDE is power.py's closed form (``compute_pangeo_power``): a group's weight is its market count, normalised over
the groups left; a group's sigma^2 is the residual of its gap (the mean of half a less the mean of half b) about the
gap's design-window level; the variance is sum_k w_k^2 sigma_k^2 times the AR(1) factor f(TP, rho) + f(TD, rho);
the MDE is 100 MULT sqrt(variance) over the weighted design-window level. sigma^2 is taken two ways: held out, over
the TP periods after the design window (PANGEO's blank window), and in sample, ss / (TD - 1). rho is pooled once on
the whole design's held-out residuals and held fixed across scenarios, so a ratio compares designs and not
estimates of rho.

Three repairs:
  drop    only part of the design is kept: every group holding a lost market is dropped whole;
  kept    each lost market leaves its group, and a group with an empty half is dropped;
  chosen  per affected group, drop it or keep the rest, the combination with the least in-sample MDE. The choice reads
          only the design window, so it can be made once the lost markets are known and before the test's data.

Sources and designs are aa_study's: 32 markets drawn from the GeoLift (TD = 60, TP = 14) or Walmart (TD = 52,
TP = 13) panel at a seeded window, PANGEO's exact design on the design window at Q = 2 (columns.solve_exact).

python -u lost_markets.py <worktree> <log> <source> <study0> <studies>
python -u lost_markets.py --summary <out> <jsonl> ...
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Iterable, List, Sequence

if __name__ == "__main__":  # pragma: no cover - the study run
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
    if sys.argv[1] != "--summary":
        sys.path.insert(0, sys.argv[1])

import numpy as np
from scipy.stats import norm

MULT = float(norm.ppf(0.975) + norm.ppf(0.80))
KEYS = ("s2_out", "s2_in")
RECOVERIES = ("drop", "kept", "chosen")
SCENARIOS = (("single", 1), ("pair", 2))


@dataclass(frozen=True, eq=False)
class Group:
    """One group of a design: its two halves and what the MDE reads from them."""
    a: tuple
    b: tuple
    weight: float
    ss: float
    s2_in: float
    s2_out: float
    resid: np.ndarray
    level: float

    @property
    def units(self) -> frozenset:
        return frozenset(self.a) | frozenset(self.b)


def group(Y, a, b, TD) -> Group:
    """The group with halves ``a`` and ``b`` on panel ``Y`` (markets x periods), split after ``TD`` periods."""
    a, b = tuple(int(u) for u in a), tuple(int(u) for u in b)
    if not a or not b or set(a) & set(b):
        raise ValueError(f"A group needs two disjoint nonempty halves; got {a} and {b}.")
    T = Y.shape[1]
    if not 2 <= TD <= T - 2:
        raise ValueError(f"The split needs two periods on each side; got TD = {TD} of {T} periods.")
    gap = Y[list(a)].mean(0) - Y[list(b)].mean(0)
    delta = gap[:TD].mean()
    e = gap[:TD] - delta
    r = gap[TD:] - delta
    return Group(a=a, b=b, weight=float(len(a) + len(b)), ss=float(e @ e), s2_in=float(e @ e) / (TD - 1),
                 s2_out=float(r @ r) / (T - TD - 1), resid=r, level=float(Y[list(a) + list(b), :TD].mean()))


def design_factor(groups: Sequence[Group], TD: int, TP: int):
    """rho pooled on the groups' held-out residuals, and the AR(1) factor f(TP, rho) + f(TD, rho)."""
    from mlsynth.utils.pangeo_helpers.power import _pooled_ar1_rho, _variance_inflation
    rho = _pooled_ar1_rho([g.resid for g in groups])
    return rho, _variance_inflation(TP, rho) + _variance_inflation(TD, rho)


def mde(groups: Sequence[Group], fac: float, key: str = "s2_out") -> float:
    """The program MDE in percent of the weighted level, power.py's closed form."""
    if key not in KEYS:
        raise ValueError(f"Unknown variance key {key!r}; expected one of {KEYS}.")
    if not groups:
        raise ValueError("A design with no groups left has no MDE.")
    w = np.array([g.weight for g in groups])
    w = w / w.sum()
    s2 = np.array([getattr(g, key) for g in groups])
    level = float(w @ np.array([g.level for g in groups]))
    return 100.0 * MULT * float(np.sqrt(np.sum(w ** 2 * s2) * fac)) / level


def _check_lost(groups, lost):
    lost = frozenset(int(u) for u in lost)
    held = frozenset().union(*(g.units for g in groups))
    if not lost <= held:
        raise ValueError(f"Lost markets {sorted(lost - held)} are not in the design.")
    return lost


def drop(groups: Sequence[Group], lost: Iterable[int]) -> List[Group]:
    """Exact subset recovery: the groups that hold no lost market, in design order."""
    lost = _check_lost(groups, lost)
    return [g for g in groups if g.units.isdisjoint(lost)]


def _repairs(groups, lost, Y, TD):
    """Per group: [the group] if untouched, else [None] plus the group without its lost markets when both halves
    keep a market."""
    out = []
    for g in groups:
        if g.units.isdisjoint(lost):
            out.append([g])
            continue
        a = [u for u in g.a if u not in lost]
        b = [u for u in g.b if u not in lost]
        out.append([None] + ([group(Y, a, b, TD)] if a and b else []))
    return out


def keep_rest(groups: Sequence[Group], lost: Iterable[int], Y, TD: int) -> List[Group]:
    """Each lost market leaves its group; a group with an empty half is dropped."""
    lost = _check_lost(groups, lost)
    return [opts[-1] for opts in _repairs(groups, lost, Y, TD) if opts[-1] is not None]


def choose(groups: Sequence[Group], lost: Iterable[int], Y, TD: int, fac: float) -> List[Group]:
    """Per affected group, drop it or keep the rest: the combination with the least in-sample MDE."""
    lost = _check_lost(groups, lost)
    combos = []
    for combo in itertools.product(*_repairs(groups, lost, Y, TD)):
        H = [h for h in combo if h is not None]
        if H:
            combos.append((mde(H, fac, "s2_in"), H))
    if not combos:
        raise ValueError(f"Every repair of the design leaves no group once markets {sorted(lost)} are lost.")
    return min(combos, key=lambda c: c[0])[1]


def scenarios(markets: Iterable[int], size: int):
    """Every set of ``size`` lost markets."""
    return list(itertools.combinations(sorted(int(u) for u in markets), size))


def evaluate(Y, design, TD: int) -> dict:
    """Every single market and every pair lost from ``design`` (a list of (half a, half b)), under each repair:
    the worst and median MDE ratio to the whole design, held out ("out") and in sample ("in")."""
    G = [group(Y, a, b, TD) for a, b in design]
    if len(G) < 3:
        raise ValueError(f"The study needs at least three groups so every pair leaves one; got {len(G)}.")
    units = [u for g in G for u in g.units]
    if len(units) != len(set(units)):
        raise ValueError("A market sits in more than one group of the design.")
    rho, fac = design_factor(G, TD, Y.shape[1] - TD)
    base = {k: mde(G, fac, k) for k in KEYS}
    K = len(G)
    out = {"markets": len(units), "groups": K, "rho": rho, "mde_out": base["s2_out"], "mde_in": base["s2_in"],
           "floor_single": float(np.sqrt(K / (K - 1))), "floor_pair": float(np.sqrt(K / (K - 2)))}
    for name, size in SCENARIOS:
        scen = scenarios(units, size)
        R = {(rec, k): [] for rec in RECOVERIES for k in KEYS}
        lost_markets = []
        for s in scen:
            lost = frozenset(s)
            designs = {"drop": drop(G, lost), "kept": keep_rest(G, lost, Y, TD), "chosen": choose(G, lost, Y, TD, fac)}
            for rec, H in designs.items():
                for k in KEYS:
                    R[rec, k].append(mde(H, fac, k) / base[k])
            lost_markets.append(sum(len(g.units) for g in G if not g.units.isdisjoint(lost)))
        for (rec, k), v in R.items():
            tag = f"{name}_{rec}_{k[3:]}"
            out[f"{tag}_worst"] = float(max(v))
            out[f"{tag}_median"] = float(np.median(v))
        out[f"{name}_drop_out_worst_markets_lost"] = lost_markets[int(np.argmax(R["drop", "s2_out"]))]
    return out


def run_study(source: str, study: int, *, data=None) -> dict:
    """One study: aa_study's panel, PANGEO's exact design on its design window, then ``evaluate``."""
    from benchmarks.studies.supergeo import aa_study as aa
    from mlsynth.utils.pangeo_helpers import columns
    if source not in aa.WINDOWS:
        raise ValueError(f"Unknown source {source!r}; expected one of {sorted(aa.WINDOWS)}.")
    TD, _ = aa.WINDOWS[source]
    Y = aa.study_panel(source, study, data=data)
    t0 = time.perf_counter()
    g, d = columns.solve_exact(np.arange(Y.shape[0]), Y[:, :TD], 2)
    secs = time.perf_counter() - t0
    design = [(tuple(int(u) for u in x["side_a"]), tuple(int(u) for u in x["side_b"])) for x in g]
    return {"source": source, "study": study, "search": d.get("search"), "secs": round(secs, 2),
            **evaluate(Y, design, TD), "design": [[list(a), list(b)] for a, b in design]}


def summarize(rows) -> dict:
    """Per source and numeric field: median, first and third quartiles, and max across studies."""
    out = {}
    for src in sorted({r["source"] for r in rows}):
        sel = [r for r in rows if r["source"] == src]
        out[src] = {"studies": len(sel)}
        for k, v in sel[0].items():
            if k in ("source", "study") or not isinstance(v, (int, float)):
                continue
            x = np.array([r[k] for r in sel], dtype=float)
            out[src][k] = (float(np.median(x)), float(np.quantile(x, 0.25)), float(np.quantile(x, 0.75)),
                           float(x.max()))
    return out


def main(argv):
    if argv[1] == "--summary":
        rows = []
        for f in argv[3:]:
            with open(f) as fh:
                rows += [json.loads(line) for line in fh]
        with open(argv[2], "w") as fh:
            for src, v in summarize(rows).items():
                fh.write(f"{src} studies {v.pop('studies')} (median [Q1, Q3] max)\n")
                for k, (m, lo, hi, mx) in v.items():
                    fh.write(f"  {k:36s} {m:9.4f} [{lo:9.4f}, {hi:9.4f}] {mx:9.4f}\n")
        return
    log, source, s0, n = argv[2], argv[3], int(argv[4]), int(argv[5])
    from benchmarks.studies.supergeo import aa_study as aa
    data = None if source == "sim" else aa.load(source)
    with open(log, "a", buffering=1) as fh:
        for s in range(s0, s0 + n):
            row = run_study(source, s, data=data)
            fh.write(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}) + "\n")


if __name__ == "__main__":  # pragma: no cover - the study run
    main(sys.argv)
