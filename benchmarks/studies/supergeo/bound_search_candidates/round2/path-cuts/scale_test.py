"""Robustness: the same small panels with paths scaled by 1e-6 and 1e6 (costs by 1e-12 and 1e12)."""
from common import *
import importlib.util
spec = importlib.util.spec_from_file_location('cand', sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
rng = np.random.default_rng(7)
bad = 0; tot = 0
for t in range(int(sys.argv[2]) if len(sys.argv) > 2 else 12):
    n = int(rng.integers(6, 13)); Q = int(rng.integers(2, 4)); kind = bs.KINDS[t % 4]; seed = int(rng.integers(0, 2**31))
    mp = 1 if rng.random() < 0.7 else int(rng.integers(2, n // 2 + 1))
    Y = bs._panel(n, kind, seed)
    for s in (1e-6, 1.0, 1e6):
        inst = bs._instance(f'scaled:{n}:{Q}:{kind}:{seed}:{s}', Y * s, Q, mp)
        try:
            v = float(mod.bound(inst)); c = bs.check(inst, v)
        except Exception as e:
            v = float('nan'); c = 'error ' + repr(e)
        tot += 1
        if c != 'valid': bad += 1
        log(f'  {inst.name} L={inst.root_bound:.4g} bound={v:.6g} {c} lift={(v-inst.root_bound)/max(abs(inst.root_bound),1e-300):.3g}')
log('scale test', sys.argv[1].split('/')[-1], 'non-valid', bad, 'of', tot)
