"""Root bound near 0: markets in near-identical pairs (optimum about 0) and a tiny-cost panel."""
from common import *
import importlib.util
spec = importlib.util.spec_from_file_location('cand', sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
rng = np.random.default_rng(3); bad = 0
for t in range(8):
    n = 8 + 2 * (t % 3); base = rng.normal(size=(n // 2, 24)).cumsum(1)
    Y = np.repeat(base, 2, axis=0) + 1e-7 * rng.normal(size=(n, 24)) * (t % 2)
    for Q in (2, 3):
        inst = bs._instance(f'zero:{n}:{Q}:{t}', Y, Q, 1)
        v = float(mod.bound(inst)); c = bs.check(inst, v); bad += c != 'valid'
        log(f'  {inst.name} L={inst.root_bound:.3g} bound={v:.3g} opt_up-free check={c}')
log('zero test non-valid', bad)
