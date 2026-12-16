import sys, os
sys.path.insert(0, '/tmp/claude-0/s/141616764323/scratchpad/bound_round2/combined')
import comb
if os.environ.get('COMB_LOG'):
    comb.LOG = open(os.environ['COMB_LOG'], 'a', buffering=1)
def bound(inst):
    return comb.bound(inst)
