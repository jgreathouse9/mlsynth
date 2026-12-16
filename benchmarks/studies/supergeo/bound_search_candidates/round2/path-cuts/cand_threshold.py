"""Reference candidate (not a path cut): the reduced-cost threshold disjunction, i.e. the iterative cutoff.
For any tau > 0 and any design D: either every group of D has rc+ < tau (then D is a design over F_tau and its
value is >= OPT(F_tau)), or some group has rc >= tau (value >= tau). With c(D) >= sum pi + sigma k + negsum
+ [sum_D rc+ + sigma(|D|-k)], the bound is L + min(tau, OPT(F_tau)) for any tau (negsum and rounding as L)."""
import sys, os, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from dfs import solve

BUDGET = float(os.environ.get('THR_BUDGET', '50'))

def _masks(members):
    m = np.zeros(members.shape[0], np.uint64)
    for p in range(members.shape[1]):
        col = members[:, p]; ok = col >= 0
        m[ok] |= (np.uint64(1) << col[ok].astype(np.uint64))
    return m

def bound(inst):
    L = float(inst.root_bound)
    rc = np.asarray(inst.reduced_costs, float)
    if inst.n > 63 or not np.isfinite(L):
        return L
    rcp = np.maximum(rc, 0.0)
    sig = max(float(inst.sigma), 0.0)
    scale = max(float(np.max(np.abs(inst.cost_up))), 1e-300)
    sizes = (inst.members >= 0).sum(1)
    pos = np.sort(rcp[rcp > 0])
    if pos.size == 0:
        return L
    best = 0.0
    T0 = time.perf_counter()
    tau = float(pos[min(pos.size - 1, 2 * inst.n)])   # first rung: a few groups past the support
    while True:
        F = np.flatnonzero(rcp < tau)
        gm = _masks(inst.members[F])
        v, nodes = solve(gm, rcp[F], sizes[F].astype(np.float64), inst.n, inst.k, sig, 2 * inst.Q, tau,
                         20_000_000)
        if v < 0:
            break
        best = max(best, min(v, tau))
        if v < tau:   # an optimum over F_tau below the cutoff: it is the exact minimum
            break
        if time.perf_counter() - T0 > BUDGET:
            break
        tau *= 1.25
    # rounding: the DFS sums at most n/2 nonnegative doubles per path; lower by a relative 2*n*u
    best = best * (1.0 - 4.0 * inst.n * 2.0 ** -53) - 2.0 ** -1074
    if best <= 0:
        return L
    tot = L + best
    return float(np.nextafter(np.nextafter(tot, -np.inf), -np.inf))
