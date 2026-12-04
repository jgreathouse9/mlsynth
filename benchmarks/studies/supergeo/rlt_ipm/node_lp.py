"""Node bounds on a small arm, without the library's searches. The optimum comes from a plain depth-first search with
the root-dual bound and a running incumbent; the proof tree then branches as the cover search does (lowest uncovered
market, one child per fitting group that holds it) and is counted from the optimum as the upper bound. Bounds at a
node S (groups fixed, slack s = (z - L) - sum rc_S, root reduced costs rc):
  A  root duals:  L + sum rc_S (the volume tree with no steps)
  B  the LP over the groups left, at every node (the most re-optimising these duals can give)
  C  that LP at depth d only, its duals inherited by every descendant
  R  DeLuxing's restricted LP (Yang, Operations Research 73 (2025), Lemma 1 and Propositions 1-2, p. 1191): the LP
     at depth d over the groups left with rc <= s/2, inherited, plus min(0, least reduced cost under its duals over
     the groups left in (s/2, s]), since a completion holds at most one group above s/2
  D  the LP of C with Lemma 1's rows sum_{rc > s/j} x <= j - 1 for j = 2, 3, 4, inherited
  E  the LP of B with the same rows, at every node
A node is pruned when its bound reaches z. With "check", a node is pruned only above z and every arm must reach a
design of cost z, which checks the bounds' validity.
python -I node_lp.py <worktree> <n> <Q> <seed> <depth> <out.json> run|check [arms, default ABCDE]"""
import os, sys, time, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
wt, n, Q, seed, DEPTH, outp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
CHECK = len(sys.argv) > 7 and sys.argv[7] == "check"   # prune only above z; every arm must reach a design of cost z
sys.path.insert(0, wt)
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import linprog
from mlsynth.utils.pangeo_helpers import columns, make_seasonal_sales_panel, prepare_pangeo_inputs

panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=seed)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1)
root = columns.root_lp(pool, k)
L = float(root.bound); rc0 = np.asarray(root.reduced_costs, float)
cost = np.asarray(pool.cost, float); inc = columns._incidence(pool.members, n)
mask = (inc * (1 << np.arange(n))).sum(axis=1).astype(np.int64)
C = cost.size

# ---- optimum by a plain depth-first search with the root-dual bound and a running incumbent (no library search) ----
FULL = (1 << n) - 1
INF = float("inf")
sys.setrecursionlimit(10000)
ord_rc = np.argsort(rc0, kind="stable")
best = [INF]


def opt(cov, used, cS, rcS):
    if cov == FULL:
        if used >= k and cS < best[0]:
            best[0] = cS
        return
    if L + rcS >= best[0] - 1e-12 * max(1.0, abs(best[0])):
        return
    low = (~cov & FULL); low = (low & -low).bit_length() - 1
    s = best[0] - L - rcS
    for j in ord_rc:                                   # cheapest reduced cost first finds a good incumbent early
        if rc0[j] > s:
            break
        if inc[j, low] and (mask[j] & cov) == 0:
            opt(cov | int(mask[j]), used + 1, cS + cost[j], rcS + rc0[j])
            s = best[0] - L - rcS


opt(0, 0, 0.0, 0.0)
z = float(best[0]); gap = z - L
TOL = 1e-9 * max(1.0, abs(z))


def resid_lp(cols, rem, kk, s=None, J=(2, 3, 4)):
    """LP over groups ``cols`` covering markets ``rem`` exactly with sum x >= kk and, when ``s`` is given, Lemma 1's
    rows sum_{root rc > s/j} x <= j - 1 (Yang 2025, p. 1191). Returns (value, y over all n, sigma, rows), rows a list
    of (threshold, j - 1, lambda <= 0)."""
    rows = np.flatnonzero(rem)
    if cols.size == 0:
        return INF, None, 0.0, []
    A = inc[np.ix_(cols, rows)].T.astype(float)
    Aub, bub, lem = [], [], []
    if kk > 0:
        Aub.append(-np.ones(cols.size)); bub.append(-float(kk))
    if s is not None:
        for j in J:
            th = s / j
            r_ = (rc0[cols] > th + TOL).astype(float)
            if r_.sum() > j - 1:
                Aub.append(r_); bub.append(float(j - 1)); lem.append((th, j - 1))
    kw = dict(A_ub=np.array(Aub), b_ub=bub) if Aub else {}
    r = linprog(cost[cols], A_eq=A, b_eq=np.ones(rows.size), bounds=(0, None), method="highs-ds", **kw)
    if r.status != 0:
        return INF, None, 0.0, []
    y = np.zeros(n); y[rows] = r.eqlin.marginals
    mu = np.asarray(r.ineqlin.marginals) if Aub else np.zeros(0)
    off = 1 if kk > 0 else 0
    sig = max(-float(mu[0]), 0.0) if kk > 0 else 0.0
    rows_ = [(th, m, min(float(mu[off + i]), 0.0)) for i, (th, m) in enumerate(lem)]
    return float(r.fun), y, sig, rows_


ARMS = sys.argv[8] if len(sys.argv) > 8 else "ABCDE"
stats = {a: dict(by_depth={}, nodes=0, lps=0, lp_cols=0, lp_s=0.0, lp_infeas=0, corr_sum=0.0, corr_n=0, lp_gain=0.0, leaf=INF)
         for a in ARMS}


def run(arm):
    st = stats[arm]

    def node(cov, used, cS, rcS, inh):
        """cov: covered mask; used: groups fixed; cS: their cost; rcS: their root rc; inh: inherited duals
        (y, sigma, rows, big), valid for every descendant of the node that solved them (see the module docstring)."""
        st["nodes"] += 1
        st["by_depth"][used] = st["by_depth"].get(used, 0) + 1
        s = gap - rcS
        rem = np.array([(cov >> i) & 1 == 0 for i in range(n)])
        kk = k - used
        if cov == FULL:
            if used >= k:
                st["leaf"] = min(st["leaf"], cS)
            return
        free = (mask & cov) == 0
        fit = free & (rc0 <= s + TOL)
        bound = L + rcS                                          # A, always valid
        newinh = inh
        if arm in "BE" or (arm in "CRD" and used == DEPTH):
            big = np.empty(0, int); srow = None
            if arm == "R":
                cols = np.flatnonzero(fit & (rc0 <= s / 2 + TOL)); big = np.flatnonzero(fit & (rc0 > s / 2 + TOL))
            else:
                cols = np.flatnonzero(fit)
                if arm in "DE":
                    srow = s
            t0 = time.perf_counter()
            v, y, sig, lrows = resid_lp(cols, rem, kk, srow)
            st["lp_s"] += time.perf_counter() - t0; st["lps"] += 1; st["lp_cols"] += int(cols.size)
            if y is None:
                st["lp_infeas"] += 1
                if arm != "R":
                    return                                       # no fractional completion: pruned
            else:
                st["lp_gain"] += (cS + v) - (L + rcS)
            newinh = (y, sig, lrows, big) if y is not None else None
        if newinh is not None:
            y, sig, lrows, big = newinh
            corr = 0.0
            if big.size:
                bb = big[(mask[big] & cov) == 0]
                bb = bb[rc0[bb] <= s + TOL]
                if bb.size:
                    rcy = cost[bb] - inc[bb][:, rem].astype(float) @ y[rem] - sig
                    corr = min(0.0, float(rcy.min()))
                    st["corr_sum"] += corr; st["corr_n"] += 1
            # Lagrangian bound over the groups still to choose: y(rem) + sigma*kk + sum lambda*(j-1) (+ the one group
            # above s/2 for R); the groups fixed since the LP node are paid at their cost in cS
            lag = float(y[rem].sum()) + sig * max(kk, 0) + sum(lam * m for _, m, lam in lrows) + corr
            bound = max(bound, cS + lag)
        if (bound > z + TOL) if CHECK else (bound >= z - TOL):
            return
        low = (~cov & FULL); low = (low & -low).bit_length() - 1
        for j in np.flatnonzero(fit & inc[:, low]):
            node(cov | int(mask[j]), used + 1, cS + cost[j], rcS + rc0[j], newinh)

    st["by_depth"] = {}
    t0 = time.perf_counter(); node(0, 0, 0.0, 0.0, None); st["s"] = time.perf_counter() - t0


for a in ARMS:
    run(a)
    if CHECK:
        assert abs(stats[a]["leaf"] - z) <= TOL, (a, stats[a]["leaf"], z)
out = dict(n=n, Q=Q, seed=seed, depth=DEPTH, k=k, groups=C, L=L, z=z, gap_pct=100 * gap / z,
           fit_root=int((rc0 <= gap + TOL).sum()), **{a: stats[a] for a in ARMS})
json.dump(out, open(outp, "w"), indent=1)
print(json.dumps(out))
