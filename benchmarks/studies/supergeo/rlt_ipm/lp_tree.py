"""What would the cut loop's cuts save as rows of every node's LP? A depth-first proof tree bounded by HiGHS at each
node, with and without the cuts of benders_pairs.py (no library change).

cut_tree.py carries the cuts with multipliers fixed at the root's and the trees grow. Here each node's LP holds the
cut rows themselves, so their multipliers are re-optimised at every node and a node's bound is never below the plain
LP's: the most the root's cuts can save without separating new ones in the tree.
Node: chosen groups D (their units covered) and the open groups (disjoint from D, not dropped). Its LP, over the
open groups: cover of every uncovered unit, sum x >= k - |D|, 0 <= x <= 1, and for each cut j
sum_open alpha_jH x_H <= -sum_{H in D} alpha_jH. Bound: cost(D) + the LP's value; the node is closed when the LP is
infeasible or the bound reaches z (1 + 1e-9), the incumbent throughout (a proof from the optimum, so the node count
does not depend on the order of the children). Open groups whose reduced cost passes the gap left are dropped for
the subtree. Branching: the uncovered unit with the fewest open groups, one child per open group holding it (the
rule of vtree.py). A node count is the number of LPs solved. Floats throughout: a measurement.
Log (<log_path>, one line per tree, written as it ends): CUTS; ROOT the root LP's value and CLOSED its share of the
gap; NODES; DEPTH the deepest node; LEAVES complete designs reached (none is below z); SECONDS.
python -u lp_tree.py <worktree> <n> <cuts.npz> <log_path> [node_limit]   (CUTS=0,25,...; PANEL_SEED)"""
import os, sys, time, logging
for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v_] = "1"
wt, n, NPZ, LOGP = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
NODE_LIMIT = int(float(sys.argv[5])) if len(sys.argv) > 5 else 2_000_000
sys.path.insert(0, wt)
import warnings; warnings.filterwarnings("ignore")
import numpy as np, scipy.sparse as sp, highspy
from fractions import Fraction
from mlsynth.utils.pangeo_helpers import columns, make_seasonal_sales_panel, prepare_pangeo_inputs

log = logging.getLogger("lp_tree"); log.setLevel(logging.INFO); log.propagate = False
fh = logging.FileHandler(LOGP, mode="w"); fh.setFormatter(logging.Formatter("%(message)s")); log.addHandler(fh)
info = log.info

Q = 2; SEED = int(os.environ.get("PANEL_SEED", "0"))
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=SEED)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = inp.Y[:, :42]
pool = columns.score_columns(idx, Y, Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
d = np.load(NPZ); z = float(d["z"]); alpha = np.asarray(d["alpha"], float); keep = np.asarray(d["keep"], np.int64)
zf = Fraction(z) * (1 + Fraction(1, 10**9)); L = float(root.bound)
assert np.array_equal(keep, np.flatnonzero(root.reduced_costs <= columns._up(zf - Fraction(root.bound))))
C = keep.size; mem = np.asarray(pool.members[keep], np.int64)
incb = columns._incidence(mem, n); inc = sp.csr_matrix(incb.astype(float))
clo = np.asarray(pool.cost_lo, float)[keep]
UP = columns._up(zf); INF = highspy.kHighsInf
CUTS = [int(v) for v in os.environ.get("CUTS", "0,25,50,100").split(",") if int(v) <= alpha.shape[0]]


def node_lp(openg, unc, k_rem, N, used):
    """The node LP over the open groups: (value, reduced costs), or (None, None) when infeasible."""
    u = np.flatnonzero(unc); m = openg.size
    rows = [inc[openg][:, u].T, sp.csr_matrix(np.ones((1, m)))]
    lo = [np.ones(u.size), [float(k_rem)]]; hi = [np.ones(u.size), [INF]]
    if N:
        rows.append(sp.csr_matrix(alpha[:N][:, openg])); lo.append(np.full(N, -INF)); hi.append(-used[:N])
    A = sp.vstack(rows).tocsc()
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)
    lp = highspy.HighsLp(); lp.num_col_ = m; lp.num_row_ = A.shape[0]
    lp.col_cost_ = clo[openg]; lp.col_lower_ = np.zeros(m); lp.col_upper_ = np.ones(m)
    lp.row_lower_ = np.concatenate(lo); lp.row_upper_ = np.concatenate(hi)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
    h.passModel(lp); h.run()
    if h.modelStatusToString(h.getModelStatus()) != "Optimal":
        return None, None
    return float(h.getInfo().objective_function_value), np.asarray(h.getSolution().col_dual, float)


def tree(N):
    nodes = leaves = deepest = 0; rootval = np.nan; t0 = time.perf_counter(); limit = False
    stack = [(np.arange(C), np.ones(n, bool), 0.0, 0, np.zeros(alpha.shape[0]), 0)]
    while stack:
        openg, unc, cost, placed, used, depth = stack.pop()
        if not unc.any():
            leaves += 1
            assert placed < k or cost >= z * (1 - 1e-9), f"a design below the optimum: {cost} against {z}"
            continue
        if nodes >= NODE_LIMIT:
            limit = True; break
        val, dj = node_lp(openg, unc, max(k - placed, 0), N, used); nodes += 1; deepest = max(deepest, depth)
        if depth == 0:
            rootval = val
        if val is None or cost + val >= UP:
            continue
        openg = openg[dj <= UP - (cost + val)]           # drop by reduced cost for this subtree
        cnt = np.asarray(inc[openg].sum(axis=0)).ravel()
        cnt[~unc] = C + 1
        i = int(np.argmin(cnt))
        for H in openg[incb[openg, i]]:
            rest = openg[np.asarray(inc[openg] @ incb[H].astype(float)).ravel() == 0]
            stack.append((rest, unc & ~incb[H], cost + clo[H], placed + 1, used + alpha[:, H], depth + 1))
    return nodes, leaves, deepest, rootval, time.perf_counter() - t0, limit


info("Problem")
info(f"  Name       : LP-bounded proof trees with the cut loop's cuts as rows, seasonal panel seed {SEED}, {n} markets, Q = 2")
info(f"  Groups     : {C:,} kept at the optimum; cuts available {alpha.shape[0]}; node limit {NODE_LIMIT:,} a tree")
info(f"  Bounds     : group LP bound L {L:.10e}; optimum z {z:.10e} ({1 - L / z:.2%} gap)")
info(f"{'CUTS':>5} {'ROOT':>13} {'CLOSED':>7} {'NODES':>10} {'DEPTH':>5} {'LEAVES':>7} {'SECONDS':>8}")
for N in CUTS:
    nodes, leaves, deepest, rv, s, limit = tree(N)
    info(f"{N:>5} {rv:13.9f} {(rv - L) / (z - L):7.1%} {nodes:>10,}{'+' if limit else ' '} {deepest:>5} {leaves:>7,} {s:8.1f}")
