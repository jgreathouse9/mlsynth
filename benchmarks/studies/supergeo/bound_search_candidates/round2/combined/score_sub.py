"""Score a candidate on chosen bench arms with the harness's evaluate (closure and seconds only)."""
import sys, json, importlib.util
from load import bs, bench
path = sys.argv[1]; arms = sys.argv[2:] or list(bs.BENCH)
b = bs.load_candidate(path)
for a in arms:
    r = bs.evaluate(b, [], [bench(a)])
    x = r['bench'][0]
    print(json.dumps(dict(arm=a, check=x.get('check'), closed_pct=None if x.get('value') is None else round(100*x['closed'], 3), seconds=x.get('seconds'), err=r['first_error'])), flush=True)
