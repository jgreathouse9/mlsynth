"""Branch on halves, solve the leaves by exact matching: nodes to prove the known optimum (Q = 2), against the
LP-bounded group tree of rlt_ipm/lp_tree.py.

A design at Q = 2 is a partition of the markets into halves of one or two markets, and a pairing of the halves into
groups; a group's cost is the level-removed squared distance between its halves' mean centred paths. A split column
is one pairing (h, h'). The column LP over split columns equals the group LP (a group's cost is its cheapest split).

Node: the halves fixed so far (their markets are decided) and the open split columns (both halves fixed, or made of
undecided markets only, and not eliminated). Node LP over the open columns: every market covered once, sum x >= k.
Closed when infeasible, when the LP value reaches z (1 + 1e-9), or when its solution is integral (a design of the
node, so the node's optimum). A node whose markets are all decided is a leaf: the minimum-weight perfect matching of
its halves (Edmonds, matching.min_weight_matching) is its optimum. Open columns whose reduced cost passes the gap
left are dropped for the subtree. z is the optimum throughout (a proof from the optimum: the count does not depend on
the order of the children).
BRANCH=multi: the undecided market with the fewest open halves, one child per half holding it.
BRANCH=binary: binary on one half, fixed or forbidden: the unfixed half whose LP mass is nearest 1/2, else (all masses
integral) an unfixed half of mass 1.
GROUP=1 also runs the group tree (lp_tree.py with no cuts) on the same LP code.
Log: one line per node (unbuffered), then a per-depth summary and a total line.
python -u halves.py <wt> <n> <z> <log> [node_limit]   (BRANCH=multi|binary, GROUP=0|1, PANEL_SEED)"""
import os, sys, time, logging
for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v_] = "1"
wt, n, z, LOGP = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
NODE_LIMIT = int(float(sys.argv[5])) if len(sys.argv) > 5 else 2_000_000
sys.path.insert(0, wt)
import warnings; warnings.filterwarnings("ignore")
import numpy as np, scipy.sparse as sp, highspy
from collections import defaultdict
from mlsynth.utils.pangeo_helpers import columns, matching, make_seasonal_sales_panel, prepare_pangeo_inputs

log = logging.getLogger("halves"); log.setLevel(logging.INFO); log.propagate = False
fh = logging.FileHandler(LOGP, mode="w"); fh.setFormatter(logging.Formatter("%(message)s")); log.addHandler(fh)
info = log.info
BRANCH = os.environ.get("BRANCH", "multi"); GROUP = os.environ.get("GROUP", "0") == "1"

Q = 2; SEED = int(os.environ.get("PANEL_SEED", "0"))
panel = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=60, seed=SEED)
inp = prepare_pangeo_inputs(df=panel, outcome="sales", arm="arm", unitid="unit", time="time")
idx = np.asarray(inp.arm_units["A"]); Y = np.asarray(inp.Y[:, :42], float)[idx]
pool = columns.score_columns(idx, inp.Y[:, :42], Q); k = columns.min_groups(n, Q, 1); root = columns.root_lp(pool, k)
L = float(root.bound); UP = z * (1 + 1e-9); INF = highspy.kHighsInf

# halves: singletons 0..n-1, then pairs (a, b), a < b
A = Y - Y.mean(axis=1, keepdims=True)
hmem = [(i, -1) for i in range(n)] + [(a, b) for a in range(n) for b in range(a + 1, n)]
hmem = np.array(hmem, np.int64); H = len(hmem)
hmask = np.array([(1 << int(a)) | ((1 << int(b)) if b >= 0 else 0) for a, b in hmem], dtype=object)
hm = np.array([int(v) for v in hmask], np.int64) if n <= 62 else None
V = np.array([A[a] if b < 0 else 0.5 * (A[a] + A[b]) for a, b in hmem])
I1, I2 = np.triu_indices(H, 1)
dis = (hm[I1] & hm[I2]) == 0
I1, I2 = I1[dis], I2[dis]


def split_cost(i, j):
    r = V[i] - V[j]
    r = r - r.mean(axis=-1, keepdims=True)
    return np.einsum("...t,...t->...", r, r)


cost = np.concatenate([split_cost(I1[s:s + 50000], I2[s:s + 50000]) for s in range(0, I1.size, 50000)])
cmask = hm[I1] | hm[I2]

# test the port: each group's cheapest split equals the pool's cost
row_of = {tuple(int(x) for x in r if x >= 0): j for j, r in enumerate(pool.members)}
grow = np.array([row_of[tuple(sorted(int(x) for x in (*hmem[a], *hmem[b]) if x >= 0))] for a, b in zip(I1, I2)])
best = np.full(len(pool), np.inf); np.minimum.at(best, grow, cost)
rel = np.abs(best - pool.cost) / np.maximum(np.abs(pool.cost), 1e-300)
assert np.isfinite(best).all() and rel.max() < 1e-9, f"split cost port: max relative error {rel.max():.3e}"

# root elimination at the root duals, both families
pi, sigma = np.asarray(root.pi, float), float(root.sigma)
inc_full = sp.csr_matrix((np.ones(2 * I1.size), (np.repeat(np.arange(I1.size), 2),
                          np.stack([hmem[I1, 0], hmem[I2, 0]], 1).ravel())), shape=(I1.size, n))
inc_full = inc_full + sp.csr_matrix((np.ones(int((hmem[I1, 1] >= 0).sum() + (hmem[I2, 1] >= 0).sum())),
                                     (np.concatenate([np.flatnonzero(hmem[I1, 1] >= 0), np.flatnonzero(hmem[I2, 1] >= 0)]),
                                      np.concatenate([hmem[I1, 1][hmem[I1, 1] >= 0], hmem[I2, 1][hmem[I2, 1] >= 0]]))),
                                    shape=(I1.size, n))
rc = cost - inc_full @ pi - sigma
keepS = np.flatnonzero(rc <= (UP - L) + 1e-12)
c1, c2, cc, cm = I1[keepS], I2[keepS], cost[keepS], cmask[keepS]
inc = inc_full[keepS].tocsr()
S = keepS.size
grc = np.asarray(root.reduced_costs, float)
keepG = np.flatnonzero(grc <= (UP - L) + 1e-12)
info("Problem")
info(f"  Name       : halves tree, BRANCH={BRANCH}, seasonal panel seed {SEED}, {n} markets, Q = 2, k = {k}")
info(f"  Columns    : {I1.size:,} split columns ({S:,} kept); {len(pool):,} groups ({keepG.size:,} kept); halves {H:,}")
info(f"  Bounds     : L {L:.10f}; z {z:.10f} ({1 - L / z:.2%} gap); port max relative error {rel.max():.2e}")


def lp(cols, incm, cvec):
    """Cover every market once and sum x >= k over the columns: (value, x, reduced costs) or (None,)*3."""
    m = cols.size
    Am = sp.vstack([incm[cols].T, sp.csr_matrix(np.ones((1, m)))]).tocsc()
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)
    hl = highspy.HighsLp(); hl.num_col_ = m; hl.num_row_ = Am.shape[0]
    hl.col_cost_ = cvec[cols]; hl.col_lower_ = np.zeros(m); hl.col_upper_ = np.ones(m)
    hl.row_lower_ = np.concatenate([np.ones(n), [float(k)]]); hl.row_upper_ = np.concatenate([np.ones(n), [INF]])
    hl.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    hl.a_matrix_.start_ = Am.indptr; hl.a_matrix_.index_ = Am.indices; hl.a_matrix_.value_ = Am.data
    h.passModel(hl); h.run()
    if h.modelStatusToString(h.getModelStatus()) != "Optimal":
        return None, None, None
    sol = h.getSolution()
    return float(h.getInfo().objective_function_value), np.asarray(sol.col_value), np.asarray(sol.col_dual)


def leaf_value(fixed):
    hs = np.flatnonzero(fixed)
    if hs.size % 2:
        return None
    W = np.zeros((hs.size, hs.size))
    for a in range(hs.size):
        W[a, a + 1:] = split_cost(np.full(hs.size - a - 1, hs[a]), hs[a + 1:])
    W = W + W.T
    return matching.min_weight_matching(W)["cost"]


ALL = (1 << n) - 1


def halves_tree():
    nodes = leaves = integral = 0; t0 = time.perf_counter(); limit = False; best_found = np.inf
    bydepth = defaultdict(lambda: [0, 0.0, 0])                 # nodes, sum of gap closed, closed
    stack = [(np.arange(S), np.zeros(H, bool), 0, 0)]
    while stack:
        openc, fixed, decided, depth = stack.pop()
        if nodes >= NODE_LIMIT:
            limit = True; break
        nodes += 1
        if decided == ALL:
            leaves += 1
            v = leaf_value(fixed)
            closed = v is None or v >= UP
            if v is not None:
                best_found = min(best_found, v)
                assert v >= z * (1 - 1e-9), f"a design below the optimum: {v} against {z}"
            bydepth[depth][0] += 1; bydepth[depth][2] += 1
            info(f"{nodes} d={depth} leaf fixed={int(fixed.sum())} val={v}")
            continue
        val, x, dj = lp(openc, inc, cc)
        if val is None:
            bydepth[depth][0] += 1; bydepth[depth][2] += 1
            info(f"{nodes} d={depth} infeasible open={openc.size}")
            continue
        bydepth[depth][0] += 1; bydepth[depth][1] += (val - L) / (z - L)
        integ = bool(np.all(np.minimum(x, 1 - x) < 1e-9))
        if val >= UP or integ:
            bydepth[depth][2] += 1
            if integ and val < UP:
                integral += 1; best_found = min(best_found, val)
            info(f"{nodes} d={depth} closed fixed={int(fixed.sum())} open={openc.size} val={val:.9f} "
                 f"gap={(val - L) / (z - L):.3f}{' integral' if integ else ''}")
            continue
        keep = dj <= UP - val
        openc, x = openc[keep], x[keep]
        h1, h2 = c1[openc], c2[openc]
        info(f"{nodes} d={depth} open fixed={int(fixed.sum())} open={openc.size} val={val:.9f} gap={(val - L) / (z - L):.3f}")
        if BRANCH == "multi":
            hs = np.unique(np.concatenate([h1, h2])); hs = hs[~fixed[hs]]
            cnt = np.zeros(n, np.int64)
            np.add.at(cnt, hmem[hs, 0], 1); sec = hmem[hs, 1]; np.add.at(cnt, sec[sec >= 0], 1)
            und = np.array([(decided >> i) & 1 == 0 for i in range(n)])
            cnt[~und] = 1 << 40
            i = int(np.argmin(cnt))
            kids = hs[(hmem[hs, 0] == i) | (hmem[hs, 1] == i)]
            for h in kids:
                f2 = fixed.copy(); f2[h] = True; d2 = decided | int(hm[h])
                ok = lambda g: f2[g] | ((hm[g] & d2) == 0)
                stack.append((openc[ok(h1) & ok(h2)], f2, d2, depth + 1))
        else:                                                  # binary
            mass = np.zeros(H); np.add.at(mass, h1, x); np.add.at(mass, h2, x)
            cand = np.flatnonzero((mass > 1e-9) & ~fixed)
            frac = cand[(mass[cand] < 1 - 1e-9)]
            h = int(frac[np.argmin(np.abs(mass[frac] - 0.5))]) if frac.size else int(cand[0])
            stack.append((openc[(h1 != h) & (h2 != h)], fixed, decided, depth + 1))      # forbidden
            f2 = fixed.copy(); f2[h] = True; d2 = decided | int(hm[h])
            ok = lambda g: f2[g] | ((hm[g] & d2) == 0)
            stack.append((openc[ok(h1) & ok(h2)], f2, d2, depth + 1))                    # fixed
    return nodes, leaves, integral, best_found, bydepth, time.perf_counter() - t0, limit


def group_tree():
    """lp_tree.py with no cuts, on the same LP code: one child per open group holding the most constrained market."""
    gm = np.asarray(pool.members[keepG], np.int64); C = keepG.size
    incg = sp.csr_matrix(columns._incidence(gm, n).astype(float)); incb = columns._incidence(gm, n)
    clo = np.asarray(pool.cost_lo, float)[keepG]
    nodes = 0; t0 = time.perf_counter(); limit = False; bydepth = defaultdict(lambda: [0, 0.0, 0])
    stack = [(np.arange(C), np.ones(n, bool), 0.0, 0, 0)]
    while stack:
        openg, unc, cst, placed, depth = stack.pop()
        if not unc.any():
            continue
        if nodes >= NODE_LIMIT:
            limit = True; break
        u = np.flatnonzero(unc); m = openg.size
        Am = sp.vstack([incg[openg][:, u].T, sp.csr_matrix(np.ones((1, m)))]).tocsc()
        h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)
        hl = highspy.HighsLp(); hl.num_col_ = m; hl.num_row_ = Am.shape[0]
        hl.col_cost_ = clo[openg]; hl.col_lower_ = np.zeros(m); hl.col_upper_ = np.ones(m)
        hl.row_lower_ = np.concatenate([np.ones(u.size), [float(max(k - placed, 0))]])
        hl.row_upper_ = np.concatenate([np.ones(u.size), [INF]])
        hl.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        hl.a_matrix_.start_ = Am.indptr; hl.a_matrix_.index_ = Am.indices; hl.a_matrix_.value_ = Am.data
        h.passModel(hl); h.run(); nodes += 1
        bydepth[depth][0] += 1
        if h.modelStatusToString(h.getModelStatus()) != "Optimal":
            bydepth[depth][2] += 1; continue
        val = float(h.getInfo().objective_function_value); dj = np.asarray(h.getSolution().col_dual)
        bydepth[depth][1] += (cst + val - L) / (z - L)
        if cst + val >= UP:
            bydepth[depth][2] += 1; continue
        openg = openg[dj <= UP - (cst + val)]
        cnt = np.asarray(incg[openg].sum(axis=0)).ravel(); cnt[~unc] = C + 1
        i = int(np.argmin(cnt))
        for g in openg[incb[openg, i]]:
            rest = openg[np.asarray(incg[openg] @ incb[g].astype(float)).ravel() == 0]
            stack.append((rest, unc & ~incb[g], cst + clo[g], placed + 1, depth + 1))
    return nodes, bydepth, time.perf_counter() - t0, limit


def summary(name, bydepth):
    info(f"{name} by depth: DEPTH NODES CLOSED MEAN_GAP_CLOSED(of nodes with an LP)")
    for d in sorted(bydepth):
        nn, s, c = bydepth[d]
        info(f"  {d:>3} {nn:>9,} {c:>9,} {s / max(nn, 1):8.3f}")


nodes, leaves, integral, bf, bd, secs, limit = halves_tree()
summary("halves", bd)
info(f"HALVES {BRANCH}: nodes {nodes:,}{'+' if limit else ''} leaves {leaves:,} integral-closed {integral:,} "
     f"best design reached {bf:.10f} seconds {secs:.1f}")
if GROUP:
    gn, gbd, gs, glim = group_tree()
    summary("group", gbd)
    info(f"GROUP: nodes {gn:,}{'+' if glim else ''} seconds {gs:.1f}")
