"""Market-space SDP bound over mixed group shapes (n-by-n signed half-weight matrix). python market_sdp.py <n>"""
import sys, time, itertools
import numpy as np, cvxpy as cp
n = int(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else "base"
d = dict(np.load(f"arm_{n}_0_2.npz", allow_pickle=True))
Y = d["Y"]; mem = d["members"]; cost = d["cost"]; z = float(d["z"]); L = float(d["L"])
Yr = Y - Y.mean(1, keepdims=True)
K = Yr @ Yr.T
def best(g):
    m = len(g); b = np.inf
    for r in range(1, m // 2 + 1):
        for A in itertools.combinations(g, r):
            B = [i for i in g if i not in A]
            if len(B) > 2: continue
            c = np.zeros(n); c[list(A)] = 1 / len(A); c[B] = -1 / len(B)
            b = min(b, float(c @ K @ c))
    return b
for j in (0, 1, len(cost) // 2, len(cost) - 1):
    g = [int(i) for i in mem[j] if i >= 0]
    print(g, cost[j], best(g))
Z = cp.Variable((n, n), PSD=True); A = cp.Variable((n, n), symmetric=True); B = cp.Variable((n, n), symmetric=True)
u = cp.Variable(n)
dg = u + (1 - u) / 4
cons = [A >= 0, B >= 0, cp.diag(A) == 0, cp.diag(B) == 0, u >= 0, u <= 1,
        Z == cp.diag(dg) + A - B, cp.sum(A, axis=1) == (1 - u) / 4, cp.sum(B, axis=1) == dg + (1 - u) / 4]
U = np.ones((n, 1))
cons += [B <= 0.25 + 0.375 * (u[:, None] @ U.T + U @ u[None, :])]
cons += [B <= 0.5 * (1 + u[:, None] @ U.T)]
t = time.time()
p = cp.Problem(cp.Minimize(cp.trace(K @ Z)), cons); p.solve(solver=cp.CLARABEL)
print(f"n={n} SDP {p.value:.6f}  LP {L:.6f}  opt {z:.6f}  closes {(p.value-L)/(z-L):.3f}  {time.time()-t:.1f}s  u sum {u.value.sum():.2f}")
