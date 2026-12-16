import sys
sys.path.insert(0, '/tmp/claude-0/s/141616764323/scratchpad/wt-bound')
from benchmarks.studies.supergeo import bound_search as bs
_recs = None
def bench(arm):
    global _recs
    if _recs is None: _recs = bs.read_records()
    return bs.bench_instance(arm, _recs, None)
