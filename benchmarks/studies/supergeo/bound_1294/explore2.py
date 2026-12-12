import os, sys
import numpy as np
from arm import build
n = int(sys.argv[1]); d = build(n)
Y = d["Y"]; mem = d["members"]; cost = d["cost"]; rc = d["rc"]; L = float(d["L"]); z = float(d["z"])
Z = Y - Y.mean(1, keepdims=True)                      # level removed
U, s, Vt = np.linalg.svd(Z, full_matrices=False)
print("singular values^2 share:", np.round(s**2 / (s**2).sum(), 4)[:10], "tail sum", (s[6:]**2).sum() / (s**2).sum())
print("total scatter", (s**2).sum(), "per market", (s**2).sum() / n)
def gcost(g, P=None):
    g = [int(v) for v in g if v >= 0]
    best = None
    import itertools
    for r in range(1, len(g) // 2 + 1):
        for A in itertools.combinations(g, r):
            B = [v for v in g if v not in A]
            if len(B) > 2 or len(A) > 2: continue
            v = Z[list(A)].mean(0) - Z[B].mean(0)
            c = v @ v
            if best is None or c < best[0]: best = (c, v)
    return best
des = np.load(f"design_{n}.npy", allow_pickle=True) if os.path.exists(f"design_{n}.npy") else None
for r in (2, 3, 4, 5, 6, 8):
    P = Vt[:r]
    if des is not None:
        sig = sum((P @ gcost(g["members"])[1]) @ (P @ gcost(g["members"])[1]) for g in des)
        tot = sum(gcost(g["members"])[0] for g in des)
        print(f"r={r}: optimal design cost {tot:.4f}, in top-{r} subspace {sig:.4f} ({sig/tot:.1%})")
# residual noise per market after removing top-5
P = Vt[:5]; R = Z - Z @ P.T @ P
print("residual scatter per market (rank-5 removed):", (R**2).sum(1).mean(), "sd", (R**2).sum(1).std())
print("if a quad's noise were independent: expected noise cost = mean ||eps||^2 =", (R**2).sum(1).mean())
if des is not None:
    print("design: groups", len(des), "cost/group", z / len(des))
    # modular part
    print("sum over markets of ||R_i||^2 / 4 =", (R**2).sum() / 4)
