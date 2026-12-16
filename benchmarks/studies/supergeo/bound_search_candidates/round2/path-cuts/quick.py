from common import *
import importlib.util
spec = importlib.util.spec_from_file_location('cand', sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
arms = sys.argv[2:]
small = bs.small_suite(int(os.environ.get('NSMALL', '0'))) if os.environ.get('NSMALL') else []
benchs = [bench(a) for a in arms]
out = bs.evaluate(mod.bound, small, benchs)
log(sys.argv[1].split('/')[-1], 'invalid', out['invalid'], 'suspect', out['suspect'], 'errors', out['errors'], out['first_error'])
for b in out['bench']:
    log('  %s closed=%.2f%% check=%s secs=%.1f' % (b['arm'], 100*b.get('closed', float('nan')), b.get('check'), b.get('seconds') or -1))
