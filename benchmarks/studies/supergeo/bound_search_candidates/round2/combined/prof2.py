import sys, time, numpy as np
import comb, kern
from load import bs, bench
for arm in sys.argv[1:]:
    I = bench(arm)
    S = comb.choose_S(I, min(I.n, comb.S_BY_Q[I.Q]))
    ctx = comb.Ctx(I, S)
    P = ctx.grid.to_int(I.pi); lam = np.full(ctx.ncls, int(ctx.grid.to_int([I.sigma])[0])); allowed = np.ones(ctx.ncls, np.bool_)
    w, arg, neg, negsel = kern.group_pass(ctx.members, ctx.grid.q, ctx.cls, lam, allowed, P, ctx.posS, ctx.trace, ctx.s, True)
    for rep in range(2):
        t = time.time(); f, ch = kern.cover_dp(w, ctx.s, ctx.members.shape[1]); t1 = time.time()
        f2, ch2 = kern.cover_dp2(w, ctx.s, ctx.members.shape[1]); t2 = time.time()
    print(arm, 'dp %.3f dp2 %.3f equal %s %s' % (t1 - t, t2 - t1, np.array_equal(f, f2), np.array_equal(ch, ch2)), flush=True)
