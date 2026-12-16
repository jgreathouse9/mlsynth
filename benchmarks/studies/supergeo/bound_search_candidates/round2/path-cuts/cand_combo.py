"""max(shape disjunction (round 1, shape_r1.py, unchanged), cheap-group packing closure (cand_pack_grow.py)).
The maximum of two valid lower bounds is a valid lower bound; each falls back to the root bound on failure."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shape_r1
import cand_pack_grow


def bound(inst):
    t = time.perf_counter()
    try:
        a = float(shape_r1.bound(inst))
    except Exception:
        a = float(inst.root_bound)
    cand_pack_grow.BUDGET = max(5.0, 50.0 - (time.perf_counter() - t))
    b = float(cand_pack_grow.bound(inst))
    return max(a, b, float(inst.root_bound))
