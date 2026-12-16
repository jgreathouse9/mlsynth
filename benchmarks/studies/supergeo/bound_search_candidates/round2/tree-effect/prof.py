import sys, cProfile, pstats
from common import *
import leaves as LV
arm = sys.argv[1]
Y, Q, k, pool, root, z_from, rows_from = setup(arm)
n = Y.shape[0]; UB = columns._up(z_from)
LV.disjunction(pool, root, n, k, Q, UB)
cProfile.run('LV.disjunction(pool, root, n, k, Q, UB)', '/tmp/claude-0/s/141616764323/scratchpad/bound_round2/tree-effect/prof.out')
pstats.Stats('/tmp/claude-0/s/141616764323/scratchpad/bound_round2/tree-effect/prof.out').sort_stats('cumtime').print_stats(18)
