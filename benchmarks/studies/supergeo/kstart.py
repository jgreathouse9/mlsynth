"""Balanced-clustering starts for PANGEO's exact solve, against the library's own start (kstart_results/DOD.md).

Every start is handed to ``columns.solve_exact`` through ``start``, so the solve keeps the cheapest of it and its own
designs, and nothing in the library changes. Arms:

  B  no start: the library as it stands;
  K  balanced k-means strata (Malinen and Franti 2014, ``strata.balanced_kmeans``) of at most STRATUM markets on the
     cost's rows, each solved exactly, their designs' union;
  L  the K strata moved by Kernighan-Lin passes to keep the most root-LP affinity inside them (``strata.affinity``,
     ``strata.kl_partition``), each solved exactly;
  G  balanced k-means clusters of 2Q markets, each one group;
  O  the design B proved: the most any start can save.

The incumbent's trajectory is read from the solve's log (``verbose=True``, a counter line every LOG_INTERVAL
seconds): every full design a line names, at the time the line was written (:func:`parse_events`). The time to an
incumbent within a share of the optimum (:func:`time_to`) and the primal integral (Berthold 2013,
:func:`primal_integral`) are computed from it.

python -I -u kstart.py <root> <generator> <n> <Q> <seed> <stage> <out.jsonl>"""
import json
import logging
import math
import os
import re
import sys
import time

import numpy as np

STRATUM = 20                 # the strata's size cap (DOD.md)
LOG_INTERVAL = 0.01          # seconds between two counter lines while a search runs (amendment 2)
WINDOW = {"rw": 42, "ar1": 42, "planted": 52, "geolift": 60}
ARMS = ("K", "L", "G", "O")  # B runs first; these rotate by the seed


# --- the incumbent's trajectory -------------------------------------------------------------------------------------

_NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
_WATCH = re.compile(r"^(?P<stage>[^:]+): (?:subproblem )?[\d,]+ nodes, [\d,]+ in all, [\d,]+ nodes/s, "
                    r"(?P<inc>no (?:subproblem )?design yet|(?P<sub>subproblem )?incumbent " + _NUM + r"), lowest leaf")
_FULL = [re.compile(p) for p in (
    r"^start design: upper bound " + _NUM + r"$",
    r"^quick search: [^,]+, [\d,]+ nodes over [\d,]+ groups, design " + _NUM + r", [\d.]+ s$",
    r"^POPMUSIC on the (?:proof's start|capped proof's design): " + _NUM + r" -> " + _NUM + r", ",
    r"^proof from the \S+ design \(" + _NUM + r"\): ",
    r"^MIP \d+ over [\d,]+ groups: " + _NUM + r" \(",
    r"^result: design " + _NUM + r", ",
)]
# stages whose counter line names no full design: the certificate searches below a cutoff, not from a design
_NO_DESIGN_STAGES = ("certificate",)


def parse_events(lines):
    """The full designs a solve's log names, as (seconds, cost), from (seconds, message) pairs in the order
    written. A counter line names the running search's incumbent; a POPMUSIC subproblem's line and the certificate's
    cutoff rounds name none and are skipped."""
    out = []
    for t, msg in lines:
        m = _WATCH.match(msg)
        if m is not None:
            if m.group("sub") is None and m.group(4) is not None and m.group("stage") not in _NO_DESIGN_STAGES:
                out.append((float(t), float(m.group(4))))
            continue
        for p in _FULL:
            m = p.match(msg)
            if m is not None:
                out.append((float(t), float(m.groups()[-1])))
                break
    return out


def incumbent_curve(events, offset=0.0):
    """The incumbent over time: (seconds + offset, cost) at each strict improvement, in time order."""
    curve, best = [], math.inf
    for t, z in sorted(events, key=lambda e: e[0]):
        if z < best:
            best = z
            curve.append((float(t) + offset, float(z)))
    return curve


def _within(z, zstar, share):
    """z is within ``share`` of the optimum zstar, allowing the rounding of a cost (1e-9 relative, 1e-12 absolute)."""
    return z <= zstar * (1.0 + share) + 1e-9 * abs(zstar) + 1e-12


def time_to(curve, zstar, share):
    """Seconds until the incumbent's cost is within ``share`` of zstar; inf if it never is."""
    for t, z in curve:
        if _within(z, zstar, share):
            return t
    return math.inf


def primal_gap(z, zstar):
    """Berthold's primal gap: 1 with no design or when the signs differ, 0 at equal costs, else
    |zstar - z| / max(|zstar|, |z|)."""
    if z is None:
        return 1.0
    if z == zstar:
        return 0.0
    if z * zstar < 0:
        return 1.0
    return abs(zstar - z) / max(abs(zstar), abs(z))


def primal_integral(curve, zstar, horizon):
    """The integral of the primal gap over [0, horizon], the gap 1 before the first design."""
    total, t_prev, z_prev = 0.0, 0.0, None
    for t, z in curve:
        if t >= horizon:
            break
        t = max(t, 0.0)
        total += primal_gap(z_prev, zstar) * (t - t_prev)
        t_prev, z_prev = t, z
    return total + primal_gap(z_prev, zstar) * max(horizon - t_prev, 0.0)


# --- panels and starts ----------------------------------------------------------------------------------------------

def panel(gen, n, seed):
    """(unit indices, Y): the arm's markets and the design window, rows indexed by the unit indices (DOD.md)."""
    if gen in ("rw", "ar1"):
        from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, prepare_pangeo_inputs
        df = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed, factor=gen)
        inp = prepare_pangeo_inputs(df=df, outcome="sales", arm="arm", unitid="unit", time="time")
        return np.asarray(inp.arm_units["A"]), np.asarray(inp.Y[:, :WINDOW[gen]], dtype=float)
    if gen == "planted":
        from benchmarks.studies.supergeo import strata_planted as sp
        YD, _, _ = sp.panel(n, seed, 0.25, 1.0)
        return np.arange(n), np.asarray(YD, dtype=float)
    if gen == "geolift":
        from benchmarks.studies.supergeo import aa_study as aa
        Yall = aa.load("geolift")
        if n > Yall.shape[0]:
            raise ValueError(f"the GeoLift panel has {Yall.shape[0]} markets; asked for {n}")
        rng = np.random.default_rng(1_000_003 * (1 + seed))
        rows = np.sort(rng.choice(Yall.shape[0], size=n, replace=False))
        start = int(rng.integers(0, Yall.shape[1] - WINDOW[gen] + 1))
        return np.arange(n), np.asarray(Yall[rows, start:start + WINDOW[gen]], dtype=float)
    raise ValueError(f"unknown generator {gen!r}")


def _budgets():
    from mlsynth.utils.pangeo_helpers import config
    return dict(search_node_limit=config.DESIGN_SEARCH_NODE_LIMIT,
                popmusic_node_limit=config.DESIGN_POPMUSIC_NODE_LIMIT,
                certify_node_limit=config.DESIGN_CERTIFY_NODE_LIMIT,
                search_work_limit=config.DESIGN_SEARCH_WORK_LIMIT,
                popmusic_work_limit=config.DESIGN_POPMUSIC_WORK_LIMIT,
                certify_work_limit=config.DESIGN_CERTIFY_WORK_LIMIT)


class _Lines(logging.Handler):
    """Every record of the solve's logger, as (seconds since ``t0``, message)."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.t0 = time.perf_counter()
        self.lines = []

    def emit(self, record):
        self.lines.append((time.perf_counter() - self.t0, record.getMessage()))


def solve(idx, Y, Q, start=None, log=True):
    """``solve_exact`` with the estimator's budgets: (design, diagnostics, events, seconds). With ``log`` the solve
    logs its counters every LOG_INTERVAL seconds and ``events`` are the full designs its log names
    (:func:`parse_events`), timed from the call; without it ``events`` is empty."""
    from mlsynth.utils.pangeo_helpers import columns
    if not log:
        t = time.perf_counter()
        ch, d = columns.solve_exact(idx, Y, Q, start=start, **_budgets())
        return ch, d, [], time.perf_counter() - t
    lg = columns.logger
    h = _Lines()
    old = (lg.level, lg.propagate, columns.LOG_INTERVAL)
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    columns.LOG_INTERVAL = LOG_INTERVAL
    try:
        h.t0 = time.perf_counter()
        ch, d = columns.solve_exact(idx, Y, Q, start=start, verbose=True, **_budgets())
        sec = time.perf_counter() - h.t0
    finally:
        lg.removeHandler(h)
        lg.setLevel(old[0])
        lg.propagate = old[1]
        columns.LOG_INTERVAL = old[2]
    d = dict(d)
    d["_lines"] = h.lines
    return ch, d, parse_events(h.lines), sec


def make_start(name, idx, Y, Q):
    """(start, build seconds, shared seconds, info) for arm K, L or G. Build seconds run from the clustering to the
    last stratum's solve; shared seconds are L's whole-arm pool and root LP, which the solve computes anyway."""
    from mlsynth.utils.pangeo_helpers import columns, strata
    n = idx.size
    t = time.perf_counter()
    X = strata.cost_rows(Y[idx], "ss_res")
    if name == "G":
        sizes = strata.split_sizes(n, 2 * Q)
        lab, _ = strata.balanced_kmeans(X, sizes, seed=0)
        start = [{"members": idx[lab == j]} for j in range(len(sizes))]
        return start, time.perf_counter() - t, 0.0, dict(groups=len(sizes))
    sizes = strata.split_sizes(n, STRATUM)
    lab, _ = strata.balanced_kmeans(X, sizes, seed=0)
    shared = 0.0
    info = dict(strata=len(sizes))
    if name == "L":
        build = time.perf_counter() - t
        t_s = time.perf_counter()
        pool = columns.score_columns(idx, Y, Q)
        root = columns.root_lp(pool, columns.min_groups(n, Q, 1))
        shared = time.perf_counter() - t_s
        t = time.perf_counter()
        A = strata.affinity(root.primal_members, root.primal_x, n)
        lab_k = lab
        lab = strata.kl_partition(A, lab_k, sizes)
        info.update(moved=int((lab != lab_k).sum()),
                    affinity_kept=strata.kept(A, lab) / max(strata.kept(A, np.zeros(n, dtype=int)), 1e-300))
        build_before = build
    elif name != "K":
        raise ValueError(f"unknown start {name!r}")
    start, status = [], []
    for j in range(len(sizes)):
        ch, d, _, _ = solve(idx[lab == j], Y, Q, log=False)
        start += ch
        status.append(d["status"])
    build = time.perf_counter() - t + (build_before if name == "L" else 0.0)
    info["strata_status"] = sorted(set(status))
    return start, build, shared, info


# --- one panel ------------------------------------------------------------------------------------------------------

def _stages(lines, total):
    """B's stage times from its log: before the proof, the proof, and after it."""
    for t, msg in lines:
        m = re.match(r"^proof from the \S+ design \(\S+\): .*, ([\d.]+) s$", msg)
        if m is not None:
            proof = float(m.group(1))
            return dict(before_proof=max(t - proof, 0.0), proof=proof, after_proof=max(total - t, 0.0))
    return dict(before_proof=total, proof=0.0, after_proof=0.0)


def _proof_start(lines):
    for _, msg in lines:
        m = re.match(r"^proof from the (\S+) design \(" + _NUM + r"\): ", msg)
        if m is not None:
            return m.group(1), float(m.group(2))
    return None, None


def _record(d, ev, sec, build=0.0, shared=0.0):
    keys = ("status", "objective_value", "objective_upper", "dual_bound", "search", "search_start", "start_upper",
            "search_nodes", "search_work", "proof_work", "certify_work", "start_popmusic_work", "popmusic_work")
    out = {k: (float(d[k]) if isinstance(d.get(k), (np.floating, float)) else
               int(d[k]) if isinstance(d.get(k), (np.integer,)) else d.get(k)) for k in keys}
    lines = d.get("_lines", [])
    src, z_from = _proof_start(lines)
    out.update(solve_seconds=sec, build_seconds=build, shared_seconds=shared, seconds=build + sec,
               events=[[t + build, z] for t, z in ev], proof_from=src, proof_from_cost=z_from,
               stages=_stages(lines, sec))
    return out


def run_panel(gen, n, Q, seed, stage, out_path):
    """Every arm on one panel after an untimed solve of it, B first, the rest rotated by the seed, B again last
    in stage 1 (DOD.md)."""
    idx, Y = panel(gen, n, seed)
    w_idx, w_Y = panel("rw", 24, 999)
    for a in ("K", "L", "G"):                              # the builders warm on a small panel
        make_start(a, w_idx, w_Y, Q)
    solve(idx, Y, Q)                                       # and the solve on the panel itself (DOD.md, amendment 1)
    base = dict(gen=gen, n=n, Q=Q, seed=seed, stage=stage)

    def emit(rec):
        with open(out_path, "a") as fh:
            fh.write(json.dumps({**base, **rec}) + "\n")

    ch_b, d, ev, sec = solve(idx, Y, Q)
    emit(dict(arm="B", **_record(d, ev, sec)))
    r = seed % len(ARMS)
    for a in ARMS[r:] + ARMS[:r]:
        try:
            if a == "O":
                start, build, shared, info = ch_b, 0.0, 0.0, {}
            else:
                start, build, shared, info = make_start(a, idx, Y, Q)
            _, d, ev, sec = solve(idx, Y, Q, start=start)
            emit(dict(arm=a, info=info, **_record(d, ev, sec, build, shared)))
        except Exception as exc:                          # recorded, not dropped: the summary reports it
            emit(dict(arm=a, error=f"{type(exc).__name__}: {exc}"))
    if stage == 1:
        _, d, ev, sec = solve(idx, Y, Q)
        emit(dict(arm="B2", **_record(d, ev, sec)))


if __name__ == "__main__":   # pragma: no cover - the study's lanes run it; kstart_summary.check reads its records
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
    root, gen, n, Q, seed, stage, out = sys.argv[1:8]
    sys.path.insert(0, root)
    import warnings
    warnings.filterwarnings("ignore")
    import mlsynth
    assert os.path.realpath(mlsynth.__file__).startswith(os.path.realpath(root)), mlsynth.__file__
    run_panel(gen, int(n), int(Q), int(seed), int(stage), out)
