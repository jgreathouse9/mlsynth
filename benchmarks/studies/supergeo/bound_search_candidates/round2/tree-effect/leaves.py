"""The shape disjunction's leaves with their duals, survivors and per-leaf proof trees.

Leaves: every design D has a shape vector v(D) (its count of groups by split shape, side_a fixing each group's shape)
with sum v = g(D) >= k. The disjunction is {v(D) = v} for v in V_g, g = k..g_t - 1, plus the tail {g(D) >= g_t}. A
leaf's rigorous Lagrangian bound L_v (shape_disjunction2) and rigorous reduced costs rc_v give, for each design D of
the leaf, cost(D) >= L_v + sum_{G in D} max(rc_v(G), 0) (each group of D adds its reduced cost, each group outside
D nothing to the sum of the negative ones). So a group survives in leaf v only if its shape is in v (or v is the
tail) and rc_v(G) <= UB - L_v; a leaf with L_v > UB holds no design below UB.

Proof: one vtree.search per live leaf over keep_v = its survivors, with k = g (or g_t), started from the leaf's
duals. Every design below the incumbent lies in one leaf and uses only that leaf's survivors, so the union of the
leaf trees sees it. Budget choice per leaf (BUDGET): 'root' passes the root's (rc, L), valid for every design; 'leaf'
passes (rc_v, L_v), valid for leaf designs, used only where every cover by keep_v with >= k groups is a leaf design
(the tail, and vec leaves with a single shape) and the root's elsewhere; 'leaf_notable' passes the leaf's everywhere
and switches the covered-set table off on multi-shape vec leaves (the table's argument needs the budget to hold for
every cover the tree may search).
"""
import math, time
from fractions import Fraction
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

import shape_disjunction2 as SD
from common import columns, cover, vtree


def shim(pool, root, n, k, Q):
    return SimpleNamespace(members=pool.members, side_a=pool.side_a, Q=Q, cost_lo=pool.cost_lo, n=n, k=k,
                           reduced_costs=root.reduced_costs, root_bound=root.bound, cost=pool.cost)


LAST = dict(status=None)
TRUST_INFEASIBLE = False


def leaf_duals(P, kind, val, rounds=4, add=4000):
    """The leaf's best rigorous bound and its duals: (bound, pi, lam (per shape key), sigma, rc). Costs scaled by
    max|cost_lo| for the LP (a power of two, so exact), duals unscaled before the rigorous evaluation."""
    n = P.n
    cols = P.cols
    scale = 2.0 ** -math.frexp(max(float(np.abs(P.lo).max()), 1e-300))[1]
    best = (-math.inf, None, None, 0.0, None)
    for rd in range(rounds):
        memb = P.members[cols]
        rr, cc = np.nonzero(memb >= 0)
        A = sp.csr_matrix((np.ones(rr.size), (memb[rr, cc], rr)), shape=(n, cols.size))
        c = P.lo[cols] * scale
        sz = P.key[cols]
        try:
            if kind == 'vec':
                S = sorted(val)
                B = sp.csr_matrix(np.array([(sz == s).astype(float) for s in S]))
                res = linprog(c, A_eq=sp.vstack([A, B]), b_eq=np.concatenate([np.ones(n), [val[s] for s in S]]),
                              bounds=(0, 1), method='highs')
            else:
                res = linprog(c, A_eq=A, b_eq=np.ones(n), A_ub=-np.ones((1, cols.size)), b_ub=[-float(val)],
                              bounds=(0, 1), method='highs')
        except Exception:
            break
        if res.status != 0:
            LAST['status'] = int(res.status)
            break
        LAST['status'] = 0
        pi = np.asarray(res.eqlin.marginals[:n], float) / scale
        lam = np.zeros(P.nkeys)
        sig = 0.0
        if kind == 'vec':
            for s, m in zip(S, res.eqlin.marginals[n:]):
                lam[s] = float(m) / scale
            const = [Fraction(float(lam[s])) * val[s] for s in S]
        else:
            sig = max(-float(res.ineqlin.marginals[0]) / scale, 0.0)
            lam[:] = sig
            const = [Fraction(sig) * int(val)]
        rc = P.rc(pi, lam)
        if kind == 'vec':
            for s in P.keys:
                if val.get(s, 0) == 0:
                    rc[P.key == s] = 0.0
        b = P.lagr(pi, const, rc)
        if b > best[0]:
            best = (b, pi, lam, sig, rc)
        neg = np.flatnonzero(rc < -1e-9 * max(abs(b), float(np.abs(P.lo).max()) * 1e-300 + 1e-300))
        if neg.size == 0:
            break
        neg = neg[np.argsort(rc[neg])[:add]]
        cols = np.union1d(cols, neg)
    return best


def disjunction(pool, root, n, k, Q, UB, tmax=120.0, rounds=4):
    """Every leaf of the disjunction expanded until the tail's bound exceeds UB: list of dicts (kind, g, val,
    bound, pi, lam, sigma, rc). The root's own (tail k) duals stand for a tail never expanded."""
    P = SD._Pool(shim(pool, root, n, k, Q))
    t0 = time.perf_counter()
    leaves = []
    g = k
    tail = dict(kind='tail', g=k, val=k, bound=float(root.bound), pi=np.asarray(root.pi, float), lam=None,
                sigma=float(root.sigma), rc=np.asarray(root.reduced_costs, float))
    while tail['bound'] <= UB and g <= n // 2 and time.perf_counter() - t0 < tmax:
        for v in SD._vectors(n, g, P.items):
            val = {s: c for s, c in v.items()}
            b, pi, lam, sig, rc = leaf_duals(P, 'vec', val, rounds)
            if pi is None:
                b, pi, lam, sig, rc = float(root.bound), root.pi, None, root.sigma, root.reduced_costs
            leaves.append(dict(kind='vec', g=g, val=val, bound=b, pi=pi, lam=lam, sigma=sig, rc=rc))
        g += 1
        if g > n // 2:
            tail = None
            break
        b, pi, lam, sig, rc = leaf_duals(P, 'tail', g, rounds)
        if pi is None:   # the root's duals hold on the tail too (sum x >= g >= k, sigma >= 0)
            b, pi, sig, rc = float(root.bound), np.asarray(root.pi, float), float(root.sigma), root.reduced_costs
        tail = dict(kind='tail', g=g, val=g, bound=b, pi=pi, lam=None, sigma=sig, rc=rc)
    if tail is not None:
        leaves.append(tail)
    return P, leaves, time.perf_counter() - t0


def survivors(P, leaf, z_up):
    """Rows that survive in the leaf at the incumbent z_up (a Fraction), rigorous; empty when the leaf's bound
    exceeds the cutoff."""
    if not math.isfinite(leaf['bound']):
        return np.zeros(0, np.int64)
    cut = columns._up(columns._cutoff(z_up) - Fraction(leaf['bound']))
    if cut < 0:
        return np.zeros(0, np.int64)
    m = leaf['rc'] <= cut
    if leaf['kind'] == 'vec':
        allowed = np.zeros(P.nkeys, bool)
        for s, c in leaf['val'].items():
            if c > 0:
                allowed[s] = True
        m &= allowed[P.key]
    return np.flatnonzero(m)


def start_multipliers(P, leaf, pool):
    """pi0, s0 for the tree: the leaf's pi with its per-shape lambda folded in, lambda_s ~ a * size + b, b >= 0
    (exact for one size); the tail's (pi, sigma) as they are."""
    if leaf['kind'] == 'tail':
        return np.asarray(leaf['pi'], float), max(float(leaf['sigma']), 0.0)
    pts = [(s // (P.Qc + 1) + s % (P.Qc + 1), float(leaf['lam'][s])) for s, c in leaf['val'].items() if c > 0]
    sizes = np.array([p[0] for p in pts], float)
    lams = np.array([p[1] for p in pts])
    if np.unique(sizes).size == 1:
        a, b = lams.mean() / sizes[0], 0.0
    else:
        X = np.c_[sizes, np.ones_like(sizes)]
        a, b = np.linalg.lstsq(X, lams, rcond=None)[0]
        if b < 0:
            a, b = float(lams @ sizes / (sizes @ sizes)), 0.0
    return np.asarray(leaf['pi'], float) + a, float(b)


def single_shape(leaf):
    return leaf['kind'] == 'vec' and sum(1 for c in leaf['val'].values() if c > 0) == 1


def leaf_proofs(P, pool, root, leaves, z_up, rows, Q, budget='leaf', order='bound', node_limit=None, log=None, intersect=True):
    """Sequential per-leaf proofs, the incumbent shared. Returns dict(best z (Fraction), rows, nodes, work,
    seconds, per-leaf list)."""
    node_limit = int(cover.SEARCH_NODE_LIMIT if node_limit is None else node_limit)
    live = sorted(leaves, key=lambda l: l['bound']) if order == 'bound' else list(leaves)
    best_z, best_rows = z_up, np.asarray(rows, np.int64)
    out = dict(nodes=0, work=0, seconds=0.0, per=[], status='proved')
    t0 = time.perf_counter()
    for leaf in live:
        keep = survivors(P, leaf, best_z)
        if intersect:   # a group of a design below the cutoff survives at the root's duals as well
            keep = np.intersect1d(keep, np.flatnonzero(root.reduced_costs <= columns._up(
                columns._cutoff(best_z) - Fraction(root.bound))))
        rec = dict(kind=leaf['kind'], g=leaf['g'], val=leaf.get('val'), bound=leaf['bound'], kept=int(keep.size))
        if keep.size == 0:
            rec.update(nodes=0, work=0, seconds=0.0, status='empty')
            out['per'].append(rec)
            continue
        pi0, s0 = start_multipliers(P, leaf, pool)
        k_leaf = int(leaf['g'])
        table = None
        exact_leaf = leaf['kind'] == 'tail' or single_shape(leaf)
        if budget == 'root' or (budget == 'leaf' and not exact_leaf):
            bud = (root.reduced_costs, root.bound)
        elif budget == 'none':
            bud = None
        else:
            rcb = np.where(np.isfinite(leaf['rc']), leaf['rc'], 0.0)
            bud = (rcb, float(leaf['bound']))
            if not exact_leaf:
                table = 0                            # 'leaf_notable'
        rl = SimpleNamespace(pi=pi0, sigma=s0)
        t = time.perf_counter()
        res = vtree.search(pool, rl, keep, k_leaf, columns._up(best_z), node_limit, budget=bud, table_entries=table)
        sec = time.perf_counter() - t
        rec.update(nodes=int(res.nodes), work=int(res.work), seconds=sec, status=res.status,
                   budget='root' if bud is not None and bud[0] is root.reduced_costs else ('none' if bud is None else 'leaf'),
                   table=table)
        out['nodes'] += int(res.nodes)
        out['work'] += int(res.work)
        if res.status != 'proved':
            out['status'] = res.status
        if res.rows.size:
            z, r = columns._incumbent(pool, [np.asarray(res.rows, np.int64)])
            if z < best_z:
                best_z, best_rows = z, r
                rec['improved'] = float(z)
        out['per'].append(rec)
        if log:
            log('    leaf', rec)
    out['seconds'] = time.perf_counter() - t0
    out['z'] = best_z
    out['rows'] = best_rows
    return out


def count_leaves(pool, root, n, k, Q, z_up):
    """Group-count leaves at the root's duals, no LP: for g = k, k+1, ..., the designs with exactly g groups cost at
    least L_g = L + sigma (g - k) (the root's Lagrangian with sum x = g; sigma >= 0, so it bounds every design with
    at least g groups too). A group of m markets fits a design of exactly g groups only if the other n - m markets
    split into g - 1 groups of 2..2Q: 2(g-1) <= n - m <= 2Q(g-1). Returns [(g, L_g, keep_g)] for every g with
    L_g <= cutoff, keep_g the rows of a fitting size with rc0 <= cutoff - L_g."""
    sizes = (pool.members >= 0).sum(axis=1)
    rc0 = root.reduced_costs
    cut = columns._cutoff(z_up)
    out = []
    g = k
    while g <= n // 2:
        Lg = columns._down(Fraction(root.bound) + Fraction(float(root.sigma)) * (g - k))
        if Fraction(Lg) > cut:
            break
        lo_m, hi_m = n - 2 * Q * (g - 1), n - 2 * (g - 1)
        fit = (sizes >= lo_m) & (sizes <= hi_m)
        keep = np.flatnonzero(fit & (rc0 <= columns._up(cut - Fraction(Lg))))
        out.append((g, Lg, keep))
        g += 1
    return out


def count_proofs(pool, root, n, k, Q, z_up, rows, log=None, budget=True):
    node_limit = int(cover.SEARCH_NODE_LIMIT)
    best_z, best_rows = z_up, np.asarray(rows, np.int64)
    out = dict(nodes=0, work=0, per=[], status='proved')
    t0 = time.perf_counter()
    for g, Lg, _ in count_leaves(pool, root, n, k, Q, z_up):
        # recompute at the current incumbent
        lv = [x for x in count_leaves(pool, root, n, k, Q, best_z) if x[0] == g]
        if not lv or lv[0][2].size == 0:
            out['per'].append(dict(g=g, kept=0))
            continue
        keep = lv[0][2]
        res = vtree.search(pool, root, keep, g, columns._up(best_z), node_limit,
                           budget=(root.reduced_costs, Lg) if budget else None)
        rec = dict(g=g, Lg=Lg, kept=int(keep.size), nodes=int(res.nodes), work=int(res.work), status=res.status)
        out['nodes'] += int(res.nodes); out['work'] += int(res.work)
        if res.status != 'proved':
            out['status'] = res.status
        if res.rows.size:
            z, r = columns._incumbent(pool, [np.asarray(res.rows, np.int64)])
            if z < best_z:
                best_z, best_rows = z, r
        out['per'].append(rec)
        if log:
            log('    count leaf', rec)
    out['seconds'] = time.perf_counter() - t0
    out['z'] = best_z
    out['rows'] = best_rows
    return out


def union_proof(P, pool, root, leaves, k, z_up, rows):
    """One tree at the root's duals over the root's survivors that survive in some leaf."""
    t0 = time.perf_counter()
    rootkeep = np.flatnonzero(root.reduced_costs <= columns._up(columns._cutoff(z_up) - Fraction(root.bound)))
    m = np.zeros(len(pool), bool)
    for l in leaves:
        m[survivors(P, l, z_up)] = True
    keep = rootkeep[m[rootkeep]]
    res = vtree.search(pool, root, keep, k, columns._up(z_up), int(cover.SEARCH_NODE_LIMIT),
                       budget=(root.reduced_costs, root.bound))
    z, r = z_up, np.asarray(rows, np.int64)
    if res.rows.size:
        z2, r2 = columns._incumbent(pool, [np.asarray(res.rows, np.int64)])
        if z2 < z:
            z, r = z2, r2
    return dict(nodes=int(res.nodes), work=int(res.work), status=res.status, z=z, rows=r, kept=int(keep.size),
                seconds=time.perf_counter() - t0)


def disjunction_restricted(pool, root, n, k, Q, z_up, tmax=60.0):
    """The shape disjunction over the root's survivors only (keep0: rc0 <= cutoff - L), one LP per leaf over every
    survivor (no pricing). Every design below the cutoff uses only survivors, so for such a design D in leaf v,
    cost(D) >= pi(N) + lam.v + sum_{G in keep0} min(rc_v(G), 0) + sum_{G in D} max(rc_v(G), 0): a bound and a
    fixing that hold for every design the proof must still see. Returns (P over the sub-pool, leaves with rc over
    the sub-pool, keep0, seconds)."""
    t0 = time.perf_counter()
    keep0 = np.flatnonzero(root.reduced_costs <= columns._up(columns._cutoff(z_up) - Fraction(root.bound)))
    sub = SimpleNamespace(members=pool.members[keep0], side_a=pool.side_a[keep0], Q=Q, cost_lo=pool.cost_lo[keep0],
                          n=n, k=k, reduced_costs=root.reduced_costs[keep0], root_bound=root.bound)
    P = SD._Pool(sub)
    P.cols = np.arange(keep0.size)
    UB = columns._up(z_up)
    leaves = []
    g = k
    tail = dict(kind='tail', g=k, val=k, bound=float(root.bound), pi=np.asarray(root.pi, float), lam=None,
                sigma=float(root.sigma), rc=np.asarray(root.reduced_costs[keep0], float))
    while tail['bound'] <= UB and g <= n // 2 and time.perf_counter() - t0 < tmax:
        for v in SD._vectors(n, g, P.items):
            val = {s: c for s, c in v.items()}
            LAST['status'] = None
            b, pi, lam, sig, rc = leaf_duals(P, 'vec', val, rounds=1)
            if pi is None and not TRUST_INFEASIBLE:
                # no LP duals (HiGHS failed, or reports the leaf infeasible, which is not certified here): the
                # root's duals bound the leaf with sum x = g, L + sigma (g - k), and the leaf's shape filter holds
                bL = columns._down(Fraction(root.bound) + Fraction(float(root.sigma)) * (g - k))
                leaves.append(dict(kind='vec', g=g, val=val, bound=bL, pi=np.asarray(root.pi, float),
                                   lam=np.full(P.nkeys, float(root.sigma)), sigma=float(root.sigma),
                                   rc=np.asarray(root.reduced_costs[keep0], float), fallback=LAST['status']))
                continue
            if pi is None and LAST['status'] == 2:
                # HiGHS reports the leaf's LP over the survivors infeasible: no design of the leaf below the
                # cutoff. Recorded as an empty leaf (bound +inf) so the count shows it.
                leaves.append(dict(kind='vec', g=g, val=val, bound=math.inf, pi=None, lam=None, sigma=0.0,
                                   rc=np.zeros(P.lo.size), infeasible=True))
                continue
            if pi is None:
                # no LP point: the root's duals bound the leaf (the tail's form is valid for every design)
                b, pi, lam, sig, rc = float(root.bound), root.pi, None, root.sigma, root.reduced_costs[keep0]
                leaves.append(dict(kind='tail', g=k, val=k, bound=b, pi=pi, lam=None, sigma=sig, rc=rc,
                                   fallback=True, vecval=val))
                continue
            leaves.append(dict(kind='vec', g=g, val=val, bound=b, pi=pi, lam=lam, sigma=sig, rc=rc))
        g += 1
        if g > n // 2:
            tail = None
            break
        b, pi, lam, sig, rc = leaf_duals(P, 'tail', g, rounds=1)
        if pi is None:
            b, pi, sig, rc = float(root.bound), np.asarray(root.pi, float), float(root.sigma), root.reduced_costs[keep0]
            g_ = k
        tail = dict(kind='tail', g=g, val=g, bound=b, pi=pi, lam=None, sigma=sig, rc=rc)
    if tail is not None:
        leaves.append(tail)
    return P, leaves, keep0, time.perf_counter() - t0


def lift(leaves, keep0, N):
    """Leaves with rc mapped to full pool rows (0 outside keep0; those rows never enter a tree)."""
    out = []
    for l in leaves:
        rc = np.zeros(N)
        rc[keep0] = l['rc']
        out.append({**l, 'rc': rc})
    return out


def split_proofs(pool, root, n, k, Q, z_up, rows, sizes, log=None):
    """Two trees, no LP: A = designs of exactly k groups (groups whose size fits k: n - m in [2(k-1), 2Q(k-1)]),
    k = k; B = designs of at least k+1 groups, k = k+1, base L + sigma (the root's Lagrangian at sum x >= k+1),
    survivors rc0 <= cutoff - (L + sigma). B is skipped when L + sigma exceeds the cutoff. A tree whose keep equals
    main's and whose k is main's is main's tree."""
    t0 = time.perf_counter()
    best_z, best_rows = z_up, np.asarray(rows, np.int64)
    out = dict(nodes=0, work=0, per=[], status='proved')
    rc0 = root.reduced_costs
    lo_m, hi_m = n - 2 * Q * (k - 1), n - 2 * (k - 1)
    for part in ('A', 'B'):
        cut = columns._cutoff(best_z)
        if part == 'A':
            base, kk = float(root.bound), k
            keep = np.flatnonzero(rc0 <= columns._up(cut - Fraction(base)))
            keep = keep[(sizes[keep] >= lo_m) & (sizes[keep] <= hi_m)]
        else:
            if k + 1 > n // 2:
                break
            base = columns._down(Fraction(root.bound) + Fraction(float(root.sigma)))
            kk = k + 1
            if Fraction(base) > cut:
                out['per'].append(dict(part=part, base=base, dead=True))
                break
            keep = np.flatnonzero(rc0 <= columns._up(cut - Fraction(base)))
        if keep.size == 0:
            continue
        res = vtree.search(pool, root, keep, kk, columns._up(best_z), int(cover.SEARCH_NODE_LIMIT),
                           budget=(rc0, base))
        rec = dict(part=part, kept=int(keep.size), nodes=int(res.nodes), work=int(res.work), status=res.status)
        out['nodes'] += rec['nodes']; out['work'] += rec['work']
        if res.status != 'proved':
            out['status'] = res.status
        if res.rows.size:
            z, r = columns._incumbent(pool, [np.asarray(res.rows, np.int64)])
            if z < best_z:
                best_z, best_rows = z, r
        out['per'].append(rec)
    out['seconds'] = time.perf_counter() - t0
    out['z'], out['rows'] = best_z, best_rows
    return out


def split2_proofs(pool, root, n, k, Q, z_up, rows, sizes, tail_lp=True, probe=0):
    """split_proofs with tree B bounded by the tail's own LP when the root's duals leave it alive: the LP
    min c x, A x = 1, sum x >= k+1, 0 <= x <= 1 over the root's survivors keep0 (every design below the cutoff uses
    only those), its duals (pi_t, sigma_t >= 0) evaluated rigorously over keep0 (shape_disjunction2's evaluation),
    giving L_t and rc_t with cost(D) >= L_t + sum_{G in D} max(rc_t, 0) for every design D of keep0 with at least
    k+1 groups. B then searches rc_t <= cutoff - L_t within keep0, k = k+1, budget (rc_t, L_t). Any LP failure keeps
    the root's form (L + sigma)."""
    t0 = time.perf_counter()
    best_z, best_rows = z_up, np.asarray(rows, np.int64)
    out = dict(nodes=0, work=0, per=[], status='proved', lp_seconds=0.0)
    rc0 = root.reduced_costs
    lo_m, hi_m = n - 2 * Q * (k - 1), n - 2 * (k - 1)
    for part in ('A', 'B'):
        cut = columns._cutoff(best_z)
        rcb = rc0
        if part == 'A':
            base, kk = float(root.bound), k
            keep = np.flatnonzero(rc0 <= columns._up(cut - Fraction(base)))
            sz = (pool.members[keep] >= 0).sum(axis=1)          # sizes of the survivors only
            keep = keep[(sz >= lo_m) & (sz <= hi_m)]
        else:
            if k + 1 > n // 2:
                break
            kk = k + 1
            base = columns._down(Fraction(root.bound) + Fraction(float(root.sigma)))
            if Fraction(base) > cut:
                out['per'].append(dict(part=part, base=base, dead='root duals'))
                break
            keep = np.flatnonzero(rc0 <= columns._up(cut - Fraction(base)))
            if probe and keep.size:
                # B's tree at the root's duals under a work cap first; the LP only when it does not finish
                res = vtree.search(pool, root, keep, kk, columns._up(best_z), int(cover.SEARCH_NODE_LIMIT),
                                   budget=(rc0, base), work_limit=int(probe))
                out['work'] += int(res.work); out['nodes'] += int(res.nodes)
                if res.status == 'proved':
                    if res.rows.size:
                        z, r = columns._incumbent(pool, [np.asarray(res.rows, np.int64)])
                        if z < best_z:
                            best_z, best_rows = z, r
                    out['per'].append(dict(part=part, kept=int(keep.size), nodes=int(res.nodes),
                                           work=int(res.work), status='proved', probe=True))
                    break
                if res.rows.size:
                    z, r = columns._incumbent(pool, [np.asarray(res.rows, np.int64)])
                    if z < best_z:
                        best_z, best_rows = z, r
                out['per'].append(dict(part='B-probe', nodes=int(res.nodes), work=int(res.work), status=res.status))
                cut = columns._cutoff(best_z)
            if tail_lp and keep.size:
                tl = time.perf_counter()
                sub = SimpleNamespace(members=pool.members[keep], side_a=pool.side_a[keep], Q=Q,
                                      cost_lo=pool.cost_lo[keep], n=n, k=kk, reduced_costs=rc0[keep],
                                      root_bound=root.bound)
                P = SD._Pool(sub)
                P.cols = np.arange(keep.size)
                b, pi, lam, sig, rct = leaf_duals(P, 'tail', kk, rounds=1)
                out['lp_seconds'] += time.perf_counter() - tl
                if pi is not None and b > base:
                    # valid over designs of `keep` with >= k+1 groups, i.e. every such design below the cutoff
                    if Fraction(b) > cut:
                        out['per'].append(dict(part=part, base=b, dead='tail LP', kept_before=int(keep.size)))
                        break
                    m = rct <= columns._up(cut - Fraction(b))
                    rcb = np.zeros(len(pool))
                    rcb[keep] = rct
                    keep, base = keep[m], b
        if keep.size == 0:
            continue
        res = vtree.search(pool, root, keep, kk, columns._up(best_z), int(cover.SEARCH_NODE_LIMIT),
                           budget=(rcb, base))
        rec = dict(part=part, kept=int(keep.size), nodes=int(res.nodes), work=int(res.work), status=res.status)
        out['nodes'] += rec['nodes']; out['work'] += rec['work']
        if res.status != 'proved':
            out['status'] = res.status
        if res.rows.size:
            z, r = columns._incumbent(pool, [np.asarray(res.rows, np.int64)])
            if z < best_z:
                best_z, best_rows = z, r
        out['per'].append(rec)
    out['seconds'] = time.perf_counter() - t0
    out['z'], out['rows'] = best_z, best_rows
    return out
