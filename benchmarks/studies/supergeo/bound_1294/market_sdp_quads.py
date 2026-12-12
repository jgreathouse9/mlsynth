"""Market-space SDP with every group two against two: a gauge of strength, valid for that restricted problem only. python market_sdp_quads.py <n> [tri]"""
import sys, time, itertools
import numpy as np, cvxpy as cp
n = int(sys.argv[1]); tri = len(sys.argv) > 2
d = dict(np.load(f"arm_{n}_0_2.npz", allow_pickle=True))
Y = d["Y"]; z = float(d["z"]); L = float(d["L"])
Yr = Y - Y.mean(1, keepdims=True); K = Yr @ Yr.T
P = cp.Variable((n, n), symmetric=True); N = cp.Variable((n, n), symmetric=True)
I = np.eye(n)
cons = [P >= 0, N >= 0, cp.diag(P) == 0, cp.diag(N) == 0, cp.sum(P, axis=1) == 1, cp.sum(N, axis=1) == 2,
        (I + P - N) >> 0, (I + P + N) >> 0, (I - P) >> 0]
if tri:
    T = np.array([(i, j, l) for i in range(n) for j in range(n) for l in range(n) if len({i, j, l}) == 3])
    i, j, l = T.T
    cons += [P[i, j] + N[i, l] <= 1 + N[j, l]]
    i, j, l = T[T[:, 0] < T[:, 1]].T
    cons += [N[i, l] + N[j, l] <= 1 + P[i, j]]
t = time.time()
p = cp.Problem(cp.Minimize(cp.trace(K @ (I + P - N)) / 4), cons); p.solve(solver=cp.CLARABEL)
print(f"n={n} tri={tri} quad SDP {p.value:.6f}  LP {L:.6f}  opt(all shapes) {z:.6f}  {time.time()-t:.1f}s")
