import sys, time, numpy as np
import comb
from load import bs, bench
arm = sys.argv[1]; T = float(sys.argv[2]); mode = sys.argv[3]
f = open(sys.argv[4], 'w', buffering=1)
I = bench(arm)
S = comb.choose_S(I, min(I.n, comb.S_BY_Q[I.Q]))
ctx = comb.Ctx(I, S)
t0 = time.time()
if mode == 'tail':
    leaf = ('tail', I.k); pi = np.asarray(I.pi, float); lam = np.full(ctx.ncls, max(I.sigma, 0))
else:
    # the min vec leaf at g=k from cheap LP
    ctx0 = comb.Ctx(I, [])
    vs = comb.vectors(I.n, I.k, ctx0.items)
    rc = np.asarray(I.reduced_costs); N = rc.size; M = min(20000, N-1)
    base = np.flatnonzero(np.isin(np.arange(N), np.argpartition(rc, M)[:M]))
    best = None
    for v in vs:
        lf = ('vec', v); d = comb.leaf_lp(ctx0, lf, base)
        if d is None: continue
        P = ctx0.grid.to_int(d[0]); Lm = ctx0.grid.to_int(d[1])
        val, _ = ctx0.evaluate(lf, P, Lm)
        if val is not None and (best is None or val < best[0]): best = (val, lf, d)
    leaf = best[1]; pi, lam = best[2]
    if mode == 'vecsig':      # start from root duals with lam = sigma
        pi = np.asarray(I.pi, float); lam = np.full(ctx.ncls, max(I.sigma, 0))
    f.write('leaf %s cheap %r\n' % (leaf, float(best[0])))
dw = comb.LeafDW(ctx, leaf, pi, lam)
while time.time() - t0 < T and not dw.done:
    dw.step()
    f.write('it %d cur %.9g best %.9g lp %s %.1fs\n' % (dw.iters, float(dw.cur), float(dw.best), dw.lpv, time.time() - t0))
