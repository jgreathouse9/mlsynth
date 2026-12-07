"""The resolution of SYNDES's and MAREX's design costs, and the stop at two noises emulated in their exact searches
(PANGEO_ROADMAP.md, phase 5g, item 3).

PANGEO stops its exact search once the gap is under two noises (``pangeo_helpers/noise.py``): the noise is how far
a design's cost moves with the estimation window, so two designs closer than that are designs the window cannot tell
apart. This study asks the same question of the other exact backends: SYNDES's two-way branch and bound
(``syndes_helpers/branch.py``), its per-unit branch and bound (``syndes_helpers/per_unit_exact.py``), and MAREX's
branch and bound for the standard design (``marex_helpers/branch.py``). Each is slow on some panels, and the question
is whether the time goes to a weak bound or to proving an optimum against designs inside the noise.

Per instance, :func:`run` records

  exact   the search as the library ships it, at its default work limit: the design S*, its cost, the time, the
          modelled work and the nodes (MAREX: the bounds lifted);
  probe   the same search under ``PROBE_WORK`` modelled seconds, doubled until it returns a design: the design S0 a
          stop would estimate its noise at, the way PANGEO's stop estimates it at the design its proof starts from.
          SYNDES's two searches hold a design before their first node (the two-way search's restarts, the per-unit
          search's best root fits), so they return at the first limit; MAREX's raises until it has one;
  noise   at S0 and at S* (:func:`noise_at`): the cost difference D = f(S') - f(S) to each one-swap neighbour S' (a
          treated unit traded for a control, :func:`swaps`) on the whole window; for the closest tenth of them
          (:func:`closest`), D again with each block of ``block`` consecutive periods left out and the fits redone,
          and the jackknife standard error (:func:`jackknife_se`); the noise is the median of those errors, as
          PANGEO's ``noise.py`` defines it. Only the closest tenth enter the median, so only they are refit;
  stop    the search again with its prune relaxed by r = NOISE_SES x noise(S0) / f(S0): a node goes once its bound
          reaches (1 - r) times the incumbent (MAREX: times its cut), so the design returned is within a factor
          1 / (1 - r) of the optimum. Its time is charged with the probe's and the noise's.

The relaxation is emulated without touching the library. SYNDES's two-way search reads its ``PRUNE_RTOL`` at the
start of each search (:func:`prune_rtol` sets it); the other two compare with the incumbent in code, so the search runs
from a copy of the module with those comparisons rewritten (:func:`patched`: MAREX's node bound and its pricing of a
subtree set by set, the per-unit search's node bound), checked to equal the library at r = 0.

Refits. A SYNDES cost is a mean over periods, so a refit on the periods left is on the whole window's scale; the
two-way refit keeps the whole window's penalty. A MAREX cost is a sum over rows, so the periods kept are weighted by
T / (T - L) and the covariate rows below the periods kept at weight one (:func:`period_weights`). The window's last
T - (T // L) L periods are in every refit.

python -u -m benchmarks.studies.design_noise.measure <log> <backend> <instance> ...

backend ``two_way`` (instances ``geolift_k6``, ``noise_k8``, ``factor_k10``, ...: syndes_global_bnb's panels at 40
units), ``marex`` (``geolift_m8``, ``walmart_m6``, ...: marex_bnb's panels) or ``per_unit`` (``geolift_k10``,
``noise_n20_k10_s0``, ...: syndes_per_unit_exact's panels). One JSON line per instance, written as it finishes.
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__":  # pragma: no cover - set only when run as a script
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_v] = "1"

import contextlib
import functools
import importlib
import importlib.util
import json
import math
import time
from fractions import Fraction
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from mlsynth.utils.pangeo_helpers.noise import NOISE_SES, check_block

#: The probe's first work limit, in modelled seconds; doubled until the search returns a design.
PROBE_WORK = 1.0

#: The module and its prune sites: a node's bound, and a set's bound when a subtree is priced, each against the cut
#: scaled by the library's own stop, which is one while that stop is off, as it is here.
MAREX_PATCH = ("mlsynth.utils.marex_helpers.branch",
               (('if bound > cut * state["keep"]:',
                 'if bound > cut * state["keep"] * (1 - RTOL):'),
                ('if cut is not None and priced[i] > round_up(cut * state["keep"]):',
                 'if cut is not None and priced[i] > round_up(cut * state["keep"] * (1 - RTOL)):')))
#: The module and its one prune site: a node's bound against the cut, which is the incumbent with the library's own
#: stop off, as it is here.
PER_UNIT_PATCH = ("mlsynth.utils.syndes_helpers.per_unit_exact",
                  (("        if bound >= cut:\n", "        if bound >= cut * (1 - RTOL):\n"),))


class NoDesign(Exception):
    """The search reached its work limit before it found a design."""


class Search(NamedTuple):
    design: Tuple[int, ...]
    value: float
    work: float
    nodes: int
    certified: bool
    seconds: float


# ---------------------------------------------------------------- neighbours, jackknife, closest tenth


def swaps(S: Sequence[int], N: int) -> List[Tuple[int, ...]]:
    """Every design one swap from ``S``: a treated unit traded for a control, in the order (treated, control)."""
    S = tuple(sorted(int(i) for i in S))
    inside = set(S)
    return [tuple(sorted([x for x in S if x != i] + [j])) for i in S for j in range(N) if j not in inside]


def jackknife_se(d: np.ndarray) -> np.ndarray:
    """``((B - 1) / B * sum_b (d_b - mean)^2)^(1/2)`` per column of the ``(B, n)`` recomputations ``d``."""
    d = np.asarray(d, dtype=float)
    B = d.shape[0]
    if B < 2:
        raise ValueError(f"The jackknife needs at least two blocks; got {B}.")
    return np.sqrt((B - 1) / B * ((d - d.mean(axis=0)) ** 2).sum(axis=0))


def closest(D: np.ndarray, N: int) -> np.ndarray:
    """The ``max(1, ceil(N / 10))`` neighbours with the smallest ``|D|``, ties in swap order."""
    return np.argsort(np.abs(np.asarray(D, dtype=float)), kind="stable")[:max(1, math.ceil(N / 10))]


def period_weights(rows: int, T: int, L: int, b: int) -> np.ndarray:
    """Row weights of a MAREX refit with block ``b`` of ``L`` periods left out: zero on the block, ``T / (T - L)`` on
    the other ``T`` periods, one on the rows below them (covariates)."""
    L = check_block(L, T)
    w = np.ones(rows)
    w[:T] = T / (T - L)
    w[b * L:(b + 1) * L] = 0.0
    return w


def _keep(T: int, L: int, b: int) -> np.ndarray:
    return np.r_[0:b * L, (b + 1) * L:T]


# ---------------------------------------------------------------- the relaxed searches


@functools.lru_cache(maxsize=None)
def patched(module: str, edits: Tuple[Tuple[str, str], ...]):
    """A copy of ``module`` with each ``(old, new)`` of ``edits`` applied (``old`` present exactly once), and
    ``RTOL = 0``."""
    base = importlib.import_module(module)
    with open(base.__file__) as fh:
        src = fh.read()
    for old, new in edits:
        if src.count(old) != 1:
            raise ValueError(f"The text to patch must occur exactly once in {module}; {old!r} occurs "
                             f"{src.count(old)} times.")
        src = src.replace(old, new)
    name = module + "_rtol"
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__, mod.__file__, mod.__source__ = base.__package__, base.__file__, src
    sys.modules[name] = mod
    exec(compile(src, base.__file__, "exec"), mod.__dict__)
    mod.RTOL = 0
    return mod


@contextlib.contextmanager
def prune_rtol(r: float):
    """SYNDES two-way's ``PRUNE_RTOL`` set to ``r`` for the block, and restored after it."""
    from mlsynth.utils.syndes_helpers import branch
    before = branch.PRUNE_RTOL
    branch.PRUNE_RTOL = r
    try:
        yield
    finally:
        branch.PRUNE_RTOL = before


class TwoWay:
    """SYNDES's two-way design of ``K`` treated units on the ``(T, N)`` panel ``Y``."""

    def __init__(self, Y, K: int, block: int):
        from mlsynth.utils.syndes_helpers.gram import TwoWayProblem
        self.Y = np.asarray(Y, dtype=float)
        self.T, self.N = self.Y.shape
        self.K, self.block = int(K), check_block(block, self.T)
        self.problem = TwoWayProblem.from_panel(self.Y)

    def search(self, r: float, limit: float) -> Search:
        from mlsynth.utils.syndes_helpers import branch
        from mlsynth.utils.syndes_helpers.exact import SubsetFilter
        from mlsynth.utils.syndes_helpers.gram import BoundEngine
        with prune_rtol(max(float(r), branch.PRUNE_RTOL)):
            t = time.perf_counter()
            out = branch.branch_and_bound(self.problem, BoundEngine.from_problem(self.problem), self.K,
                                          SubsetFilter(), work_limit=limit)
            seconds = time.perf_counter() - t
        return Search(tuple(sorted(int(i) for i in out.treated)), float(out.value), float(out.work), int(out.nodes),
                      bool(out.certified), seconds)

    def price(self, sets, b: Optional[int] = None) -> np.ndarray:
        from mlsynth.utils.syndes_helpers.exact import _price_exactly
        from mlsynth.utils.syndes_helpers.gram import TwoWayProblem
        prob = self.problem if b is None else TwoWayProblem.from_panel(
            self.Y[_keep(self.T, self.block, b)], lam=self.problem.lam)
        return np.asarray(_price_exactly(prob, np.asarray(sets, dtype=np.int64))[0], dtype=float)


class Marex:
    """MAREX's standard design of ``m`` treated markets: ``B``'s columns over ``T`` periods (and any covariate rows
    below them), the target ``A``."""

    def __init__(self, B, A, T: int, m: int, block: int):
        self.B, self.A = np.asarray(B, dtype=float), np.asarray(A, dtype=float)
        self.N, self.T, self.m = self.B.shape[1], int(T), int(m)
        self.block = check_block(block, self.T)

    def search(self, r: float, limit: float) -> Search:
        from mlsynth.utils.marex_helpers.exact import SearchNotClosed
        from mlsynth.utils.syndes_helpers.exact import SubsetFilter
        mod = patched(*MAREX_PATCH)
        mod.RTOL = Fraction(r)
        t = time.perf_counter()
        try:
            res = mod.branch_and_bound(self.B, self.A, [self.m], filt=SubsetFilter(), work_limit=limit)
        except SearchNotClosed as e:
            raise NoDesign(str(e)) from e
        finally:
            mod.RTOL = 0
        seconds = time.perf_counter() - t
        d = res.designs[0]
        return Search(tuple(sorted(int(i) for i in d.treated)), float(d.value), float(res.work), int(res.lifts),
                      res.open == 0, seconds)

    def price(self, sets, b: Optional[int] = None) -> np.ndarray:
        from mlsynth.utils.marex_helpers.exact import side_fit
        B, A = self.B, self.A
        if b is not None:
            w = np.sqrt(period_weights(B.shape[0], self.T, self.block, b))
            keep = w > 0
            B, A = B[keep] * w[keep, None], A[keep] * w[keep]
        out = []
        for S in sets:
            C = [j for j in range(self.N) if j not in set(S)]
            out.append(side_fit(B, A, list(S))[0] + side_fit(B, A, C)[0])
        return np.asarray(out)


class PerUnit:
    """SYNDES's per-unit design of ``K`` treated units on the ``(T, N)`` panel ``Y``, at the library's penalty."""

    def __init__(self, Y, K: int, block: int):
        from mlsynth.utils.syndes_helpers.optimization import estimate_lambda
        self.Y = np.asarray(Y, dtype=float)
        self.T, self.N = self.Y.shape
        self.K, self.block = int(K), check_block(block, self.T)
        self.lam = float(estimate_lambda(self.Y))

    def search(self, r: float, limit: float) -> Search:
        from mlsynth.utils.syndes_helpers.exact import SubsetFilter
        mod = patched(*PER_UNIT_PATCH)
        mod.RTOL = float(r)
        t = time.perf_counter()
        try:
            fits = mod.UnitFits(self.Y, self.lam)
            out = mod._search(fits, self.K, SubsetFilter.build(None, None, None, None, N=self.N), limit)
        finally:
            mod.RTOL = 0
        seconds = time.perf_counter() - t
        return Search(tuple(sorted(int(i) for i in out.treated)), float(out.value), float(out.work), int(out.nodes),
                      bool(out.closed), seconds)

    def price(self, sets, b: Optional[int] = None) -> np.ndarray:
        from mlsynth.utils.syndes_helpers.per_unit_exact import UnitFits, _price
        Y = self.Y if b is None else self.Y[_keep(self.T, self.block, b)]
        fits = UnitFits(Y, self.lam)
        return np.asarray([_price(fits, S) for S in sets])


def scaled(a, c: float):
    """The same instance with the outcome multiplied by ``c``."""
    if isinstance(a, Marex):
        return Marex(a.B * c, a.A * c, T=a.T, m=a.m, block=a.block)
    return type(a)(a.Y * c, a.K, a.block)


# ---------------------------------------------------------------- the measurement


def noise_at(a, S: Sequence[int]) -> Dict:
    """The noise of instance ``a``'s cost at design ``S`` (module docstring), and what it rests on."""
    t = time.perf_counter()
    S = tuple(sorted(int(i) for i in S))
    nb = swaps(S, a.N)
    full = a.price([S] + nb)
    D = full[1:] - full[0]
    near = closest(D, a.N)
    sets = [S] + [nb[i] for i in near]
    B = a.T // a.block
    d = np.empty((B, near.size))
    for b in range(B):
        v = a.price(sets, b)
        d[b] = v[1:] - v[0]
    se = jackknife_se(d)
    return dict(design=list(S), f=float(full[0]), noise=float(np.median(se)), neighbours=len(nb),
                closest=int(near.size), closest_D=[float(x) for x in D[near]],
                closest_z=[float(x) for x in D[near] / se], min_D=float(np.abs(D).min()),
                seconds=time.perf_counter() - t)


def probe(a, limit: float, start: float = PROBE_WORK) -> Tuple[Search, float]:
    """The search under ``start`` modelled seconds, doubled until it returns a design (at most ``limit``)."""
    w = float(start)
    while True:
        try:
            return a.search(0.0, w), w
        except NoDesign:
            if w >= limit:
                raise
            w = min(2.0 * w, float(limit))


def _search(s: Search) -> Dict:
    return dict(design=list(s.design), value=s.value, work=s.work, nodes=s.nodes, certified=s.certified,
                seconds=s.seconds)


def run(a, limit: float) -> Dict:
    """One instance: the exact search, the probe, the noise at the probe's design and at the optimum, and the stop."""
    exact = a.search(0.0, limit)
    pr, used = probe(a, limit)
    n0, n1 = noise_at(a, pr.design), noise_at(a, exact.design)
    r = NOISE_SES * n0["noise"] / n0["f"]
    stop = a.search(r, limit)
    return dict(N=a.N, T=a.T, block=a.block, blocks=a.T // a.block, exact=_search(exact),
                probe={**_search(pr), "work_limit": used}, noise_probe=n0, noise_optimum=n1,
                stop={**_search(stop), "rtol": r, "rel_above": stop.value / exact.value - 1.0,
                      "same_design": stop.design == exact.design,
                      "total_seconds": pr.seconds + n0["seconds"] + stop.seconds})


def instances(backend: str, names: Sequence[str]):
    """``(name, instance, work limit)`` for each name of a backend (module docstring)."""
    for name in names:
        kind, _, size = name.rpartition("_")
        if backend == "two_way" and kind in ("geolift", "noise", "factor") and size[:1] == "k":
            from benchmarks.studies.syndes_global_bnb.run import PANELS
            from mlsynth.utils.syndes_helpers.branch import WORK_LIMIT
            yield name, TwoWay(PANELS[kind](40), int(size[1:]), 7 if kind == "geolift" else 1), WORK_LIMIT
        elif backend == "marex" and kind in ("geolift", "walmart") and size[:1] == "m":
            from benchmarks.studies.marex_bnb.panels import geolift, walmart
            from mlsynth.utils.marex_helpers.branch import WORK_LIMIT
            B, A = geolift() if kind == "geolift" else walmart()
            T, L = (90, 7) if kind == "geolift" else (100, 1)
            yield name, Marex(B, A, T=T, m=int(size[1:]), block=L), WORK_LIMIT
        elif backend == "per_unit" and name in ("geolift_k10",) or (
                backend == "per_unit" and name.startswith("noise_n") and name.count("_") == 3):
            from mlsynth.utils.syndes_helpers.per_unit_exact import WORK_LIMIT
            if name == "geolift_k10":
                from benchmarks.studies.marex_bnb.panels import geolift
                yield name, PerUnit(geolift()[0], 10, 7), WORK_LIMIT
            else:
                from benchmarks.studies.syndes_per_unit_exact.run import _noise
                _, n, k, s = name.split("_")
                yield name, PerUnit(_noise(int(n[1:]), int(s[1:])), int(k[1:]), 1), WORK_LIMIT
        else:
            raise ValueError(f"Unknown instance {name!r} for backend {backend!r}.")


def main(argv):  # pragma: no cover - the study runs
    import warnings
    warnings.filterwarnings("ignore")
    log, backend, names = argv[1], argv[2], argv[3:]
    rng = np.random.default_rng(0)                    # compile and warm each backend before the first timing
    Y = np.cumsum(rng.normal(size=(12, 2)), 0) @ rng.uniform(0.5, 1.5, (2, 8)) + rng.normal(size=(12, 8))
    warm = {"two_way": TwoWay(Y, 3, 2), "per_unit": PerUnit(Y, 3, 2),
            "marex": Marex(Y + 10, (Y + 10).mean(1), T=12, m=3, block=2)}[backend]
    run(warm, 1e6)
    with open(log, "a", buffering=1) as fh:
        for name, a, limit in instances(backend, names):
            fh.write(json.dumps({"backend": backend, "instance": name, **run(a, limit)}) + "\n")


if __name__ == "__main__":  # pragma: no cover - the study runs
    main(sys.argv)
