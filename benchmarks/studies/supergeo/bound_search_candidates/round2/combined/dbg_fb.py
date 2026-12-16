import sys, numpy as np, io
import comb
from load import bs
comb.LOG = sys.stdout
comb.BUDGET = 5
Y = bs._panel(10, 'iid', 331702645, T=24)
for T in (3, 8, 24):
    rng = np.random.default_rng(331702645)
    Y = rng.normal(size=(10, T))
    inst = bs._instance('x', Y, 4, 1)
    print('T', T, 'k', inst.k, 'L', inst.root_bound)
    comb.bound(inst)
