import sys, time, numpy as np
import comb, kern
from load import bs, bench
arm = sys.argv[1]
I = bench(arm)
S = comb.choose_S(I, min(I.n, comb.S_BY_Q[I.Q]))
ctx = comb.Ctx(I, S)
P = ctx.grid.to_int(I.pi); lam = np.full(ctx.ncls, int(ctx.grid.to_int([I.sigma])[0])); allowed = np.ones(ctx.ncls, np.bool_)
for rep in range(3):
    t = time.time(); w, arg, neg, negsel = kern.group_pass(ctx.members, ctx.grid.q, ctx.cls, lam, allowed, P, ctx.posS, ctx.trace, ctx.s, True); t1 = time.time()
    f, ch = kern.cover_dp(w, ctx.s, ctx.members.shape[1]); t2 = time.time()
    print('pass %.3f dp %.3f' % (t1 - t, t2 - t1), flush=True)
dw = comb.LeafDW(ctx, ('tail', I.k), I.pi, np.full(ctx.ncls, I.sigma))
for it in range(12):
    t = time.time(); dw.step(); print('step %.3f' % (time.time() - t), flush=True)
