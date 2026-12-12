"""Descent from the differencing start by exact re-solves of unions of groups (quads only: n a multiple of 4).
N2: every pair of groups, their 8 markets re-partitioned into two quads with their best splits (35 partitions).
N3: every triple of groups among each group's nearest groups, 12 markets, 5,775 partitions.
python unions.py <markets> [reference cost] [neighbours for N3]"""
import os, sys, time, itertools, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.simplefilter("ignore")
import numpy as np
sys.argv_keep = sys.argv[:]; n = int(sys.argv[1]); ref = float(sys.argv[2]) if len(sys.argv) > 2 else None
NB = int(sys.argv[3]) if len(sys.argv) > 3 else 6
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "differencing.py")).read().split("t = time.time()")[0]
exec(src)
def tables(m):                                   # 4-subsets of range(m), and the partitions of range(m) into quads
    subs = list(itertools.combinations(range(m), 4)); pos = {s: i for i, s in enumerate(subs)}
    parts = []
    def rec(left, acc):
        if not left: parts.append(acc); return
        f = left[0]
        for rest in itertools.combinations(left[1:], 3):
            s = (f,) + rest; rec(tuple(u for u in left if u not in s), acc + [pos[s]])
    rec(tuple(range(m)), [])
    return np.array(subs), np.array(parts)
T = {8: tables(8), 12: tables(12)}
def resolve(units):
    subs, parts = T[len(units)]; P = X[np.asarray(units)][subs]            # (S, 4, T)
    s = [((P[:, 0] + P[:, i] - P[:, j] - P[:, k]) ** 2).sum(1) / 4 for i, j, k in ((1, 2, 3), (2, 1, 3), (3, 1, 2))]
    s = np.array(s); best = s.min(0); which = s.argmin(0)
    tot = best[parts].sum(1); b = int(tot.argmin()); out = []
    for si in parts[b]:
        u = [units[x] for x in subs[si]]; i, j, k = ((1, 2, 3), (2, 1, 3), (3, 1, 2))[which[si]]
        out.append((u[0], u[i], u[j], u[k]))
    return float(tot[b]), out
t = time.time(); q = by_differences(matching(sq(X, X))); c0 = cost(q); msg = [f"start {c0:.4f} ({time.time() - t:.1f}s)"]
def sweep(k):
    global q
    moved = True; sweeps = 0
    while moved:
        moved = False; sweeps += 1
        mid = np.array([X[list(g)].mean(0) for g in q]); near = np.argsort(sq(mid, mid), axis=1)[:, 1:NB + 1]
        combos = itertools.combinations(range(len(q)), 2) if k == 2 else \
            {tuple(sorted((i, a, b))) for i in range(len(q)) for a, b in itertools.combinations(near[i], 2)}
        for c in sorted(combos):
            units = [u for i in c for u in q[i]]; old = sum(cost([q[i]]) for i in c)
            new, groups = resolve(units)
            if new < old * (1 - 1e-12):
                for i, g in zip(c, groups): q[i] = g
                moved = True
    return sweeps
s2 = sweep(2); msg.append(f"N2 {cost(q):.4f} ({time.time() - t:.1f}s, {s2} sweeps)")
while True:
    before = cost(q); s3 = sweep(3); s2 = sweep(2)
    msg.append(f"N3+N2 {cost(q):.4f} ({time.time() - t:.1f}s)")
    if cost(q) >= before * (1 - 1e-9): break
assert sorted(u for g in q for u in g) == list(range(n))
print(f"n {n}: " + "; ".join(msg) + (f"; final {cost(q) / ref:.3f} of the reference {ref}" if ref else ""), flush=True)
