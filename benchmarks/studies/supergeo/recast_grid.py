"""Budget-arm panels for the solver benchmark grid, from the Recast simulation study's data-generating process.

The process is mlsynth's port of the GeoLift simulation study (``simulate_recast_panel``, cited in
``SOURCES.md``): lognormal market baselines, a linear trend, a day-of-week season and AR(1) noise scaled by
each market's baseline. Scenario A1 is the base, A2 inflates one market's level fivefold, and A4 shortens
the panel to 30 design days. A3 is left out: it fixes the market count at 10, and the grid varies the
market count itself.

The construction of the three series is this study's, not the Recast study's: the KPI and the two covariates
are three independent draws of the same scenario over the same number of markets, with seeds that never
collide across panels. No effect is added; the design window is the scenario's pre-period and the held-out
window its post-period.
"""
import numpy as np

from mlsynth.utils.geox_helpers.simulate import simulate_recast_panel

SCENARIOS = ("A1", "A2", "A4")
SERIES = 3
MAX_SEED = 999_999


def series_seed(seed, j):
    """The generator seed of series ``j`` (0 the KPI, 1 and 2 the covariates) of panel ``seed``."""
    return 10 * seed + j + 7


def recast_panel(seed, n=28, scenario="A1", **_):
    """Design and held-out arrays, markets x days x series (KPI, two covariates), and each market's community
    (all zero: the Recast markets have none). Takes the place of ``covariate_paths.panel``, whose other
    arguments it ignores. Raises ``ValueError`` for a scenario outside ``SCENARIOS``, fewer than four
    markets, or a seed outside 0..``MAX_SEED``."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}, got {scenario!r}")
    if n < 4:
        raise ValueError(f"a panel needs at least four markets, got {n}")
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be in 0..{MAX_SEED}, got {seed}")
    series = []
    for j in range(SERIES):
        wide, _, _, pre = simulate_recast_panel(scenario, 0.0, series_seed(seed, j), n_control=n - 1)
        series.append(wide.to_numpy().T)
    X = np.stack(series, axis=2)
    return X[:, :pre], X[:, pre:], np.zeros(n, dtype=int)


HIGHS_STATUS = {0: "optimal", 1: "time_limit", 2: "infeasible", 3: "unbounded"}
HIGHS_ARMS = {"highs": True, "highs-presolve-off": False}  # the grid's HiGHS arms: whether each presolves
SOLVERS = ("capped", "bespoke") + tuple(HIGHS_ARMS)


def highs_record(res, seconds, columns):
    """One HiGHS solve as a record: the status by name ("other" for a code outside ``HIGHS_STATUS``), the
    weather cost of its design (None without one), its dual bound, the relative gap between them (None
    without both), the MIP nodes, the seconds and the number of columns."""
    weather = res.fun
    bound = getattr(res, "mip_dual_bound", None)
    gap = None if weather is None or bound is None else (weather - bound) / max(abs(weather), 1e-300)
    return {"status": HIGHS_STATUS.get(int(res.status), "other"), "weather": weather, "bound": bound, "gap": gap,
            "mip_nodes": getattr(res, "mip_node_count", None), "seconds": seconds, "columns": columns}


def highs_case(table, cap, time_limit, disp=False, presolve=True):
    """HiGHS on the budget arm: the exact cover of least weather cost whose sales cost is at most ``cap``,
    over every column of ``table``, at a relative gap of zero and within ``time_limit`` seconds, with HiGHS's
    own log on standard output when ``disp``. Returns ``highs_record`` of the solve.

    ``presolve`` is HiGHS's own default, on. On these models it is most of the solve: at 40 markets (304,590
    columns) it took 219 to 241 s of solves of 255 to 322 s and its memory passed 13 GB on one panel, and with
    it off two of those cells solved in 48 and 215 s within 3.4 GB. The grid runs both."""
    import time
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix
    from benchmarks.studies.supergeo import covariate_paths as cp
    if not time_limit > 0:
        raise ValueError("time_limit must be positive")
    A = cp._cover_matrix(table)
    m = A.shape[1]
    t = time.perf_counter()
    res = milp(table["weather"], integrality=np.ones(m), bounds=Bounds(0, 1),
               constraints=[LinearConstraint(A, 1, 1),
                            LinearConstraint(csr_matrix(table["kpi"][None, :]), -np.inf, cap)],
               options={"mip_rel_gap": 0.0, "time_limit": float(time_limit), "disp": bool(disp),
                        "presolve": bool(presolve)})
    return highs_record(res, time.perf_counter() - t, m)


def bespoke_case(S, W, table, cap, time_limit, node_limit=10**6, trace=None, log=None, clock=None):
    """The study's branch and bound on the budget arm (the warm arm on the filtered groups, as
    ``cover_branch.run`` with ``filtered`` and ``warm``), within ``time_limit`` seconds of ``clock``. ``trace``
    receives the filter event and every event of the search; ``log`` one row per node. Returns the record:
    seconds, the filter's kept groups and seconds, nodes solved and left open, whether the search proved its
    design and why it stopped if not, the bound, the weather and sales cost of the design, and the root's
    bound and weather with the relative gaps at the root and at the end. ``branch_and_bound`` refuses a
    time limit that is not positive."""
    import time
    from benchmarks.studies.supergeo import cover_branch as cb
    from benchmarks.studies.supergeo import covariate_paths as cp
    t = time.perf_counter()
    groups = cb.budget_groups(table, cap)
    t_filter = time.perf_counter() - t
    if trace is not None:
        trace({"event": "filter", "kept_groups": len(groups), "groups": len(table["members"]),
               "seconds": t_filter})
    hot = cb.warm_node(S, W, table, cap, groups=groups)
    root = {}

    def node(cons, tr, incumbent):
        out = hot(cons, tr, incumbent)
        if not root:
            root.update(bound=out["bound"], weather=out["incumbent_weather"])
        return out
    out = cb.branch_and_bound(node, cap, node_limit=node_limit, log=log, trace=trace, with_incumbent=True,
                              time_limit=time_limit, clock=clock)
    rel = lambda w, b: (w - b) / abs(w)
    return {"seconds": time.perf_counter() - t, "kept_groups": len(groups), "filter_seconds": t_filter,
            "nodes": out["nodes"], "open": out["open"], "proved": out["proved"], "stopped": out["stopped"],
            "bound": out["bound"], "weather": out["weather"], "sales": cp.design_cost(S, out["design"]),
            "gap": rel(out["weather"], out["bound"]), "root_bound": root["bound"],
            "root_weather": root["weather"], "root_gap": rel(root["weather"], root["bound"])}


def capped_case(S, W, table, cap, time_limit, trace=None, progress=None, clock=None):
    """The capped tree on the budget arm (``capped_tree.solve``: the root of ``cover_branch``, POPMUSIC under
    the cap, then the proof tree on a thread of its own beside a deep POPMUSIC pass), within ``time_limit``
    seconds of ``clock``. ``trace`` receives the root event, one event a try, a cluster and a pass (the deep
    pass's with ``deep`` True), and one a proof run; ``progress`` is the proof tree's counter array. Returns
    the record: the keys of ``bespoke_case`` that apply (``nodes`` are the last proof run's), with each stage's
    seconds, the weather after the root and after the finder, the finder's clusters searched
    (``finder_moves``), tries and nodes, the deep pass's limit, seconds, weather, clusters, nodes, covers taken
    and stop, and the proof's runs and nodes over both. The seconds are wall time: two threads work while the
    proof and the deep pass overlap (``deep_seconds`` of ``proof_seconds``). ``solve`` refuses a time limit
    that is not positive."""
    import time
    from benchmarks.studies.supergeo import capped_tree as ct
    t = time.perf_counter()
    out = ct.solve(S, W, table, cap, time_limit=time_limit, trace=trace, clock=clock,
                   progress=progress)
    rel = lambda w, b: (w - b) / abs(w)
    return {"seconds": time.perf_counter() - t, "kept_groups": out["kept_groups"],
            "kept_columns": out["columns"], "nodes": out["proof_nodes"], "proved": out["status"] == "proved",
            "stopped": out["stopped"], "bound": out["bound"], "weather": out["weather"], "sales": out["sales"],
            "gap": rel(out["weather"], out["bound"]), "root_bound": out["root_bound"],
            "root_weather": out["root_weather"], "root_gap": rel(out["root_weather"], out["root_bound"]),
            "mu": out["mu"], "root_seconds": out["root_seconds"], "finder_seconds": out["finder_seconds"],
            "finder_weather": out["finder_weather"], "finder_moves": out["finder_moves"],
            "finder_tries": out["finder_tries"], "finder_nodes": out["finder_nodes"],
            "finder_improved": out["finder_improved"], "finder_stopped": out["finder_stopped"],
            "deep_limit": out["deep_limit"], "deep_seconds": out["deep_seconds"],
            "deep_weather": out["deep_weather"], "deep_moves": out["deep_moves"],
            "deep_nodes": out["deep_nodes"], "deep_improved": out["deep_improved"],
            "deep_stopped": out["deep_stopped"], "proof_runs": out["proof_runs"],
            "proof_nodes_all": out["proof_nodes_all"],
            "proof_seconds": out["proof_seconds"], "proof_improved": out["proof_improved"]}


def main(argv=None):  # pragma: no cover - the grid run itself, measured by its records
    """Run the grid: every scenario x market count x seed x cap, each solver in turn on one thread, within
    one time limit. One record per (case, solver) goes to ``<out>/grid.jsonl`` (copied to parquet after each
    case), and every event to the gitignored ``traces/`` beside this file: the bespoke search's events and
    per-node progress, the library search's log, and HiGHS's own log. A rerun skips the records already
    written."""
    import argparse
    import contextlib
    import json
    import logging
    import os
    import subprocess
    import sys
    import time
    import pandas as pd
    from benchmarks.studies.supergeo import cover_branch as cb
    from benchmarks.studies.supergeo import covariate_paths as cp
    from mlsynth.utils.pangeo_helpers import columns
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    p.add_argument("--markets", nargs="+", type=int, default=[40, 60, 75])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--eps", nargs="+", type=float, default=[0.01, 0.02, 0.05, 0.1])
    p.add_argument("--solvers", nargs="+", default=["capped", "bespoke", "highs"], choices=SOLVERS)
    p.add_argument("--time-limit", type=float, default=1800.0)
    p.add_argument("--out", default=os.path.join(here, "cover_grid_results"))
    a = p.parse_args(argv)
    traces = os.path.join(here, "traces", "cover_grid")
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(traces, exist_ok=True)
    out = os.path.join(a.out, "grid.jsonl")
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            done.add((r["scenario"], r["n"], r["seed"], round(r["eps"], 6), r["solver"]))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=here).stdout.strip()
    threads = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                              "NUMBA_NUM_THREADS")}
    lib = logging.getLogger("mlsynth.utils.pangeo_helpers")
    for sc in a.scenarios:
        for n in a.markets:
            for seed in a.seeds:
                todo = [(e, s) for e in a.eps for s in a.solvers if (sc, n, seed, round(e, 6), s) not in done]
                if not todo:
                    continue
                XD, XH, _ = recast_panel(seed, n=n, scenario=sc)
                CD, _ = cp.prepare(XD, XH, 1.0)
                S, W = CD[:, :, 0], cp.stack(CD[:, :, 1:])
                t = time.perf_counter()
                zK = cp.design_cost(S, columns.solve_exact(np.arange(n), np.ascontiguousarray(S), cp.Q)[0])
                zk_seconds = time.perf_counter() - t
                t = time.perf_counter()
                table = cp.column_table(S, W)
                table_seconds = time.perf_counter() - t
                for eps, solver in todo:
                    cap = (1 + eps) * zK * (1 + 1e-12) + 1e-12
                    stem = os.path.join(traces, f"{sc}_{n}_{seed}_{eps:g}_{solver}")
                    head = {"scenario": sc, "n": n, "seed": seed, "eps": eps, "solver": solver,
                            "time_limit": a.time_limit, "z_kpi": zK, "zk_seconds": zk_seconds,
                            "columns": len(table["members"]), "table_seconds": table_seconds,
                            "commit": commit, "threads": threads}
                    if solver == "capped":
                        import threading
                        from benchmarks.studies.supergeo import capped_tree as ct
                        t0 = time.perf_counter()
                        prog, over = np.zeros(ct.PROGRESS), threading.Event()
                        with open(stem + ".jsonl", "w", buffering=1) as tf, \
                                open(stem + ".progress", "w", buffering=1) as pf:
                            def sample():
                                while not over.wait(1.0):
                                    pf.write(f"nodes {int(prog[ct.P_NODES])} incumbent {prog[ct.P_UPPER]:.10g} "
                                             f"depth {int(prog[ct.P_DEPTH])} root {int(prog[ct.P_ROOT_DONE])}/"
                                             f"{int(prog[ct.P_ROOT_TOTAL])} designs {int(prog[ct.P_DESIGNS])} "
                                             f"over_cap {int(prog[ct.P_OVER])} sales_cuts "
                                             f"{int(prog[ct.P_SALES_CUTS])} bound_cuts {int(prog[ct.P_BOUND_CUTS])} "
                                             f"{time.perf_counter() - t0:.1f}s\n")
                            th = threading.Thread(target=sample, daemon=True)
                            th.start()
                            try:
                                rec = capped_case(
                                    S, W, table, cap, a.time_limit, progress=prog,
                                    trace=lambda e: tf.write(json.dumps(
                                        {**head, "t": time.perf_counter() - t0, **e}, default=float) + "\n"))
                            finally:
                                over.set()
                                th.join()
                    elif solver == "bespoke":
                        t0 = time.perf_counter()
                        with open(stem + ".jsonl", "w", buffering=1) as tf, \
                                open(stem + ".progress", "w", buffering=1) as pf:
                            handler = logging.FileHandler(stem + ".library.log", mode="w")
                            handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
                            lib.addHandler(handler)
                            lib.setLevel(logging.DEBUG)
                            try:
                                rec = bespoke_case(
                                    S, W, table, cap, a.time_limit,
                                    trace=lambda e: tf.write(json.dumps(
                                        {**head, "t": time.perf_counter() - t0, **e}, default=float) + "\n"),
                                    log=lambda node, open_, bound, Wb, depth: pf.write(
                                        f"node {node} open {open_} depth {depth} bound {bound:.10g} "
                                        f"incumbent {Wb:.10g} {time.perf_counter() - t0:.1f}s\n"))
                            finally:
                                lib.removeHandler(handler)
                                handler.close()
                        try:
                            cb.trace_to_parquet(stem + ".jsonl")
                        except Exception as exc:  # the jsonl is the record; the parquet copy is a convenience
                            sys.stderr.write(f"parquet copy failed for {stem}: {exc!r}\n")
                    else:
                        sys.stdout.flush()
                        saved = os.dup(1)
                        with open(stem + ".highs.log", "w") as hf:
                            os.dup2(hf.fileno(), 1)
                            try:
                                with contextlib.redirect_stdout(hf):
                                    rec = highs_case(table, cap, a.time_limit, disp=True,
                                                     presolve=HIGHS_ARMS[solver])
                            finally:
                                sys.stdout.flush()
                                os.dup2(saved, 1)
                                os.close(saved)
                    with open(out, "a") as f:
                        f.write(json.dumps({**head, **rec}, default=float) + "\n")
                    pd.read_json(out, lines=True).drop(columns=["threads"]).to_parquet(out[:-6] + ".parquet")
                    print(f"{sc} n={n} seed={seed} eps={eps:g} {solver}: {rec['seconds']:.1f}s "
                          f"weather {rec['weather']} bound {rec['bound']}", flush=True)


if __name__ == "__main__":  # pragma: no cover - entry point
    main()
