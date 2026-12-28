"""The automatic strata where the library splits an arm: past 148 markets at Q = 2 (PANGEO_ROADMAP.md, phase 4b,
"Where the library splits"). No library code.

python -u strata_large.py <worktree> <log> <n> <seed> <mask> [<max_stratum_size>]

The twin test's grouped factor panel (four communities, design window 52, held out 52) with n markets, through
PANGEO with Q = 2 and every default (max_stratum_size when given). The neighbourhood step is wrapped to capture the design it receives (the pair
passes' design) and the one it returns, so one run gives both. Logged: strata sizes, in-sample and held-out cost of
the pair passes' design and of the final design, the neighbourhood sweeps and moves, and seconds for the whole fit
and for the neighbourhoods. No exact whole-arm design exists at these sizes to compare with."""
import os, sys, time, math, logging, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
wt, LOGP, n, seed, mask = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
CAP = int(sys.argv[6]) if len(sys.argv) > 6 else None
sys.path.insert(0, wt)
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from mlsynth import PANGEO
from mlsynth.utils.pangeo_helpers import strata

log = logging.getLogger("real"); log.setLevel(logging.INFO); log.propagate = False
fh = logging.FileHandler(LOGP, mode="a"); fh.setFormatter(logging.Formatter("%(message)s")); log.addHandler(fh)
TD = TH = 52
rng = np.random.default_rng(seed)
r, M, K = 4, 2, 4
e = rng.standard_normal((r + M, TD + TH + 200)); F = np.zeros_like(e)
for t in range(1, F.shape[1]):
    F[:, t] = 0.5 * F[:, t - 1] + e[:, t]
F = F[:, 200:]
z = np.repeat(np.arange(K), n // K)
lam = rng.normal(0, math.sqrt(9 / r), (K, r))[z] + rng.normal(0, 0.375, (n, r))
Y = lam @ F[:r] + rng.normal(0, mask * 1.5, (n, M)) @ F[r:] + rng.standard_normal((n, TD + TH)) + 100
df = pd.DataFrame([(f"m{i:03d}", t, float(Y[i, t]), "A") for i in range(n) for t in range(TD + TH)],
                  columns=["unit", "time", "sales", "arm"])
captured = {}
real_hood = strata.resolve_neighbourhoods


def spy(groups, X, solve, limit, **kw):
    t = time.perf_counter()
    out = real_hood(groups, X, solve, limit, **kw)
    captured.update(before=list(groups), after=out[0], seconds=time.perf_counter() - t, limit=limit)
    log.info(f"# neighbourhoods done: limit {limit}, sweeps {out[1]['sweeps']}, moves {out[1]['moves']}, "
             f"{captured['seconds']:.1f} s")
    return out


strata.resolve_neighbourhoods = spy
log.info(f"# n {n}, seed {seed}, mask {mask}, Q 2, frac_E 0.5 (design 52, held out 52)")
t0 = time.perf_counter()
res = PANGEO(dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=2, frac_E=0.5,
                  compute_power=False, display_graphs=False, refit_design=False,
                  **({"max_stratum_size": CAP} if CAP else {}))).fit()
total = time.perf_counter() - t0
rep = res.automatic_strata["A"]


def cost(groups, W):
    return math.fsum(float(((lambda d: d - d.mean())(W[g["side_a"]].mean(axis=0) - W[g["side_b"]].mean(axis=0)) ** 2).sum())
                     for g in groups)


YD, YH = Y[:, :TD], Y[:, TD:]
b_in, b_out = cost(captured["before"], YD), cost(captured["before"], YH)
a_in, a_out = cost(captured["after"], YD), cost(captured["after"], YH)
log.info(f"sizes {rep.sizes} passes {rep.passes} unions {rep.moves} | start {rep.cost_start:.2f} | pairs in {b_in:.2f} "
         f"out {b_out:.2f} | hoods in {a_in:.2f} out {a_out:.2f} (in {a_in / b_in:.3f}, out {a_out / b_out:.3f}) | "
         f"sweeps {rep.neighbourhood_sweeps} moves {rep.neighbourhood_moves} | hood s {captured['seconds']:.1f} "
         f"total s {total:.1f}")
log.info("# done")
