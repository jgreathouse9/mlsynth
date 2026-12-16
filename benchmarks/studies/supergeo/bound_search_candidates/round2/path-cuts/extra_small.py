from common import *
import importlib.util
spec = importlib.util.spec_from_file_location('cand', sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
small = bs.small_suite(int(sys.argv[2]), seed=int(sys.argv[3]))
out = bs.evaluate(mod.bound, small, [])
lifted = 0
log('extra small', sys.argv[1].split('/')[-1], 'count', len(small), 'seed', sys.argv[3], 'invalid', out['invalid'], 'suspect', out['suspect'], 'errors', out['errors'], out['first_error'], out['first_invalid'])
