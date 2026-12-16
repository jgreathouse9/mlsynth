import sys, os, pickle, time
sys.path.insert(0, '/tmp/claude-0/s/141616764323/scratchpad/wt-bound')
from benchmarks.studies.supergeo import bound_search as bs
D = '/tmp/claude-0/s/141616764323/scratchpad/bound_round2/cluster-scale/cache'
os.makedirs(D, exist_ok=True)
def get(arm):
    p = os.path.join(D, arm.replace(':', '_') + '.pkl')
    if os.path.exists(p):
        return pickle.load(open(p, 'rb'))
    inst = bs.bench_instance(arm, bs.read_records())
    pickle.dump(inst, open(p, 'wb'), protocol=4)
    return inst
