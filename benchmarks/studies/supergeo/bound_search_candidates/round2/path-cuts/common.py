import sys, os, time, math
sys.path.insert(0, '/tmp/claude-0/s/141616764323/scratchpad/wt-bound')
os.environ.setdefault('NUMBA_CACHE_DIR', '/tmp/claude-0/s/141616764323/scratchpad/nc_bound')
import numpy as np
from benchmarks.studies.supergeo import bound_search as bs
LOG = None
def log(*a):
    global LOG
    if LOG is None:
        LOG = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'progress.log'), 'a', buffering=1)
    s = ' '.join(str(x) for x in a)
    LOG.write(s + '\n'); LOG.flush(); print(s, flush=True)
_R = None
def bench(arm):
    global _R
    if _R is None: _R = bs.read_records()
    return bs.bench_instance(arm, _R)
def masks(members):
    m = np.zeros(members.shape[0], np.uint64)
    for p in range(members.shape[1]):
        col = members[:, p]
        ok = col >= 0
        m[ok] |= (np.uint64(1) << col[ok].astype(np.uint64))
    return m
