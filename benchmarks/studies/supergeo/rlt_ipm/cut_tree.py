"""Do the cut loop's cuts shorten the proof? The cuts of benders_pairs.py, carried into PANGEO's two searches as
shifted group costs (no library change).

A cut sum_H alpha_H x_H <= 0 holds for every design costing at most z (benders_pairs.py). With multipliers
lam >= 0, such a design x has c'x >= c'x + sum_j lam_j alpha_j'x = ctilde'x, ctilde = c + sum_j lam_j alpha_j, so a
lower bound on ctilde over the designs below a node is a lower bound on their costs (the Lagrangian relaxation of
the cut rows; columns._residual_lp does the same with clique rows, and here the right-hand sides are 0, so no
constant is owed). For the first N cuts, the master LP (cover, cardinality, the N cuts) over the kept groups gives
pi, sigma and lam (minus the cut rows' duals); then
  ctilde_lo = cost_lo + lam'alpha less a rounding margin;  rc = ctilde_lo - pi(G) - sigma;
  B = sum pi + k sigma + sum min(rc, 0), the weak-duality bound;  kept: the groups with rc <= z (1 + 1e-9) - B.
Two searches over the kept groups, each bounding with ctilde_lo and pricing leaves at the true costs:
  gated   cover.search, node bounds from the root's duals (its shifted-cost path, with no clique);
  volume  vtree._tree, every node's pi and sigma re-optimised by the volume algorithm, lam fixed at the root's.
Elimination alone (E_ columns): the same kept groups searched with the true costs and no shift, at the duals of the
group LP over them, which is solved again and its own reduced costs applied until no group leaves (E_KEPT groups,
E_CLOSED the share of the gap that LP's bound closes).
Each runs twice: from z (1 + 1e-9), the proof that no design is cheaper (PROOF, the node count compared), and from
z (1 + 1e-6), where it must return the optimum (FIND; a test that the cuts and the shift lose no optimal design,
asserted). Row "root" is the library's root LP and searches as shipped; row 0 is the master with no cut, the control
for the choice among optimal duals; row "pair" (SURVIVORS=<npz> from rlt_scale.py) is elimination at the pair LP's
own duals, with its bound. Floats throughout: a measurement, not a rigorous proof.
Log (<log_path>, one line per row, written as it ends): CUTS; BOUND B; CLOSED its share of the gap between the group
LP bound and the optimum; KEPT groups; then per search the PROOF's nodes and seconds and the FIND's nodes; then
E_KEPT, E_CLOSED and the two searches' PROOF nodes under elimination alone.
python -u cut_tree.py <worktree> <n> <cuts.npz> <log_path> [node_limit]   (CUTS=0,25,50,...; PANEL_SEED)"""
import os, sys, time, logging
for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v_] = "1"
wt, n, NPZ, LOGP = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
NODE_LIMIT = int(float(sys.argv[5])) if len(sys.argv) > 5 else 50_000_000
sys.path.insert(0, wt)
import warnings; warnings.filterwarnings("ignore")
import numpy as np, scipy.sparse as sp, highspy
from fractions import Fraction
from mlsynth.utils.pangeo_helpers import columns, cover, vtree, make_seasonal_sales_panel, prepare_pangeo_inputs

log = logging.getLogger("cut_tree"); log.setLevel(logging.INFO); log.propagate = False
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
C = keep.size; mem = np.ascontiguousarray(pool.members[keep], dtype=np.int64)
inc = columns._incidence(mem, n).astype(float)
clo = np.asarray(pool.cost_lo, float)[keep]; cup = np.asarray(pool.cost_up, float)[keep]
UP_PROOF = columns._up(zf); UP_FIND = z * (1 + 1e-6)
INF = highspy.kHighsInf
CUTS = [int(v) for v in os.environ.get("CUTS", "0,25,50,100,200").split(",") if int(v) <= alpha.shape[0]]


def master(N, live=None):
    """pi, sigma, lam and the LP value of the master with the first N cuts, over the groups ``live`` (all if None)."""
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)
    A = sp.vstack([sp.csr_matrix(inc.T), sp.csr_matrix(np.ones((1, C)))] + ([sp.csr_matrix(alpha[:N])] if N else [])).tocsc()
    lp = highspy.HighsLp(); lp.num_col_ = C; lp.num_row_ = n + 1 + N
    on = np.ones(C) if live is None else np.isin(np.arange(C), live).astype(float)
    lp.col_cost_ = clo; lp.col_lower_ = np.zeros(C); lp.col_upper_ = on
    lp.row_lower_ = np.r_[np.ones(n), float(k), np.full(N, -INF)]; lp.row_upper_ = np.r_[np.ones(n), INF, np.zeros(N)]
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
    h.passModel(lp); h.run()
    assert h.modelStatusToString(h.getModelStatus()) == "Optimal"
    y = np.asarray(h.getSolution().row_dual, float)
    return y[:n], max(float(y[n]), 0.0), np.maximum(-y[n + 1:], 0.0), float(h.getInfo().objective_function_value)


def gated(rt, rows, best_up):
    t = time.perf_counter(); r = cover.search(pool, rt, rows, k, Q, float(best_up), NODE_LIMIT)
    return r.status, int(r.nodes), float(r.upper), time.perf_counter() - t


def volume(lo_k, up_k, mem_k, pi, sigma, best_up):
    prog = cover.new_progress(); t = time.perf_counter()
    st, upper, pos, nodes, lowest = vtree._tree(
        mem_k, vtree._group_masks(mem_k, vtree._words(n)), np.ascontiguousarray(lo_k), np.ascontiguousarray(up_k), n,
        int(k), np.ascontiguousarray(pi, dtype=float), float(max(sigma, 0.0)), float(best_up), int(vtree.ITERATIONS),
        True, NODE_LIMIT, prog, max(int(vtree.PROGRESS_EVERY), 1), float(vtree.PRICING_KAPPA))
    return ("node_limit" if st else "proved"), int(nodes), float(upper), time.perf_counter() - t


lim = lambda s, v: f"{v:,}" + ("" if s == "proved" else "+")


def alone(el):
    """Elimination alone over the kept positions ``el``: true costs, the group LP over them solved again and its
    reduced costs applied until no group leaves, then both searches. Returns the E_ columns."""
    while True:
        pe, se, _, _ = master(0, el)
        rce = clo - inc @ pe - se
        Be = float(pe.sum() + k * se + np.minimum(rce[el], 0.0).sum())
        nxt = el[rce[el] <= UP_PROOF - Be]
        if nxt.size == el.size:
            break
        el = nxt
    full_e = np.full(len(pool), np.inf); full_e[keep] = rce
    rte = columns._Duals(pe, se, full_e)
    seg, neg, _, _ = gated(rte, keep[el], UP_PROOF); seg2, _, ueg2, _ = gated(rte, keep[el], UP_FIND)
    sev, nev, _, _ = volume(clo[el], cup[el], np.ascontiguousarray(mem[el]), pe, se, UP_PROOF)
    sev2, _, uev2, _ = volume(clo[el], cup[el], np.ascontiguousarray(mem[el]), pe, se, UP_FIND)
    return (f"{el.size:>6,} {(Be - L) / (z - L):8.1%} {lim(seg, neg):>11} {found(seg2, ueg2):>5} {lim(sev, nev):>11} "
            f"{found(sev2, uev2):>5}")


def found(status, upper):
    assert status != "proved" or upper <= z * (1 + 1e-8), f"the search from above the optimum returned {upper}, optimum {z}"
    return "ok" if status == "proved" else "limit"


info("Problem")
info(f"  Name       : proof trees with the cut loop's cuts as shifted costs, seasonal panel seed {SEED}, {n} markets, Q = 2")
info(f"  Groups     : {C:,} kept at the optimum; cuts available {alpha.shape[0]}; node limit {NODE_LIMIT:,} a search")
info(f"  Bounds     : group LP bound L {L:.10e}; optimum z {z:.10e} ({1 - L / z:.2%} gap)")
info(f"{'CUTS':>5} {'BOUND':>13} {'CLOSED':>7} {'KEPT':>6} | {'G_PROOF':>11} {'G_S':>7} {'G_FIND':>11} {'G_OK':>5} | "
     f"{'V_PROOF':>11} {'V_S':>7} {'V_FIND':>11} {'V_OK':>5} | {'E_KEPT':>6} {'E_CLOSED':>8} {'EG_PROOF':>11} {'EG_OK':>5} "
     f"{'EV_PROOF':>11} {'EV_OK':>5}")
# compile both kernels before any timing
cover.search(pool, root, keep, k, Q, float(UP_PROOF), 10); vtree.search(pool, root, keep, k, float(UP_PROOF), 10)

sg, ng, ug, tg = gated(root, keep, UP_PROOF); sg2, ng2, ug2, _ = gated(root, keep, UP_FIND)
sv, nv, uv, tv = volume(clo, cup, mem, np.asarray(root.pi, float), float(root.sigma), UP_PROOF)
sv2, nv2, uv2, _ = volume(clo, cup, mem, np.asarray(root.pi, float), float(root.sigma), UP_FIND)
info(f"{'root':>5} {L:13.9f} {0:7.1%} {C:>6,} | {lim(sg, ng):>11} {tg:7.2f} {lim(sg2, ng2):>11} {found(sg2, ug2):>5} | "
     f"{lim(sv, nv):>11} {tv:7.2f} {lim(sv2, nv2):>11} {found(sv2, uv2):>5}")
for N in CUTS:
    pi, sigma, lam, val = master(N)
    shift = lam @ alpha[:N] if N else np.zeros(C)
    lo = clo + shift - 1e-12 * (np.abs(clo) + (lam @ np.abs(alpha[:N]) if N else 0.0))
    rc = lo - inc @ pi - sigma
    B = float(pi.sum() + k * sigma + np.minimum(rc, 0.0).sum())
    live = np.flatnonzero(rc <= UP_PROOF - B); rows = keep[live]
    full_rc = np.full(len(pool), np.inf); full_rc[keep] = rc
    full_lo = np.asarray(pool.cost_lo, float).copy(); full_lo[keep] = lo
    rt = columns._Duals(pi, sigma, full_rc, (), np.zeros(0), full_lo)
    sg, ng, ug, tg = gated(rt, rows, UP_PROOF); sg2, ng2, ug2, _ = gated(rt, rows, UP_FIND)
    sv, nv, uv, tv = volume(lo[live], cup[live], np.ascontiguousarray(mem[live]), pi, sigma, UP_PROOF)
    sv2, nv2, uv2, _ = volume(lo[live], cup[live], np.ascontiguousarray(mem[live]), pi, sigma, UP_FIND)
    info(f"{N:>5} {B:13.9f} {(B - L) / (z - L):7.1%} {live.size:>6,} | {lim(sg, ng):>11} {tg:7.2f} {lim(sg2, ng2):>11} "
         f"{found(sg2, ug2):>5} | {lim(sv, nv):>11} {tv:7.2f} {lim(sv2, nv2):>11} {found(sv2, uv2):>5} | {alone(live)}")
if os.environ.get("SURVIVORS"):                          # the pair LP's own duals (rlt_scale.py SAVE_SURVIVORS)
    d2 = np.load(os.environ["SURVIVORS"]); assert np.array_equal(d2["keep"], keep)
    live = np.asarray(d2["live"], np.int64); B = float(d2["B"])
    info(f"{'pair':>5} {B:13.9f} {(B - L) / (z - L):7.1%} {live.size:>6,} | {'':>11} {'':>7} {'':>11} {'':>5} | "
         f"{'':>11} {'':>7} {'':>11} {'':>5} | {alone(live)}")
info("")
info("A count followed by + reached the node limit. G_: gated search; V_: volume tree.")
