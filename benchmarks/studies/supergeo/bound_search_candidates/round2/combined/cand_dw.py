"""Candidate: partial Lagrangian bound keeping the exact-cover rows of a dense market subset S.

bound = max over multipliers (pi on S^c rows, sigma >= 0 on sum x >= k) of
    sum_{i in S^c} pi_i + sigma k + DP_S(r) + sum_{g subset S^c} min(0, r_g),
    r_g = cost_lo_g - sigma - sum_{i in g \\ S} pi_i,
DP_S = least sum of r over groups whose traces on S partition S (bitmask DP). Multipliers by Dantzig-Wolfe
column generation (box-stabilised), the value evaluated rigorously (directed rounding) at every dual point.
"""
import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from dw import dw_bound
from lpx import lp_primal, dense_S

S_BY_Q = {2: 20, 3: 17}
TIME = float(os.environ.get('CAND_TIME', '45'))


def bound(inst):
    L = float(inst.root_bound)
    n = inst.n
    s = min(n, S_BY_Q.get(inst.Q, 16))
    if s >= n:
        S = np.arange(n)
    else:
        cols, x, _ = lp_primal(inst)
        S = dense_S(inst, s, cols, x)
    best, _, _ = dw_bound(inst, S, iters=200, alpha=0.5, time_limit=TIME, box=0.05)
    if not np.isfinite(best):
        return L
    return max(L, float(best))
