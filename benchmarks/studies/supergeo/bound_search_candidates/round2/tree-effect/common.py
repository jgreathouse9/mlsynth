"""Shared setup for the tree-effect study: an arm's pool, root LP, the library's proof start (start design then
POPMUSIC, as columns._exact does with its defaults), and main's proof (columns._search_from)."""
import os, sys, time, pickle
from fractions import Fraction
import numpy as np

WT = '/tmp/claude-0/s/141616764323/scratchpad/wt-bound'
sys.path.insert(0, WT)
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'cache')
os.makedirs(CACHE, exist_ok=True)

from benchmarks.studies.supergeo import bound_search as bs  # noqa: E402
from mlsynth.utils.pangeo_helpers import columns, cover, popmusic, vtree  # noqa: E402

ARMS = ("geolift:4", "geolift:5", "geolift:6", "geolift:15", "seasonal:20:rw:4", "seasonal:32:rw:3",
        "seasonal:40:rw")


class Log:
    def __init__(self, path):
        self.f = open(path, 'a', buffering=1)

    def __call__(self, *a):
        s = ' '.join(str(x) for x in a)
        self.f.write(s + '\n')
        self.f.flush()
        sys.stdout.write(s + '\n')
        sys.stdout.flush()


def setup(arm):
    """(Y, Q, k, pool, root, z_from (Fraction), rows_from): the proof's start exactly as columns._exact builds it
    with every default (quick search 0 nodes -> start design; POPMUSIC on it)."""
    Y, Q = bs._bench_panel(arm)
    n = Y.shape[0]
    pool = columns.score_columns(np.arange(n), Y, Q)
    k = columns.min_groups(n, Q, 1)
    root = columns.root_lp(pool, k)
    cp = os.path.join(CACHE, arm.replace(':', '_') + '_start.pkl')
    if os.path.exists(cp):
        d = pickle.load(open(cp, 'rb'))
        rows_from = np.asarray(d['rows'], np.int64)
        assert d['L'] == root.bound
    else:
        # run the library's exact solve once and capture the proof's start (whatever stage built it)
        got = {}
        orig = columns._search_from

        def spy(pool_, root_, k_, Q_, node_limit, z_up, rows, **kw):
            got.setdefault('rows', np.asarray(rows, np.int64).tolist())
            got.setdefault('z', float(z_up))
            return orig(pool_, root_, k_, Q_, node_limit, z_up, rows, **kw)
        columns._search_from = spy
        try:
            t = time.perf_counter()
            _, d = columns.solve_exact(np.arange(n), Y, Q)
            got['e2e_seconds'] = time.perf_counter() - t
        finally:
            columns._search_from = orig
        got.update(status=d['status'], opt=float(d['objective_upper']), L=root.bound,
                   stages={kk: d.get(kk) for kk in ('score_seconds', 'lp_seconds', 'solve_seconds', 'mip_solves',
                                                    'search_start', 'search_nodes')})
        pickle.dump(got, open(cp, 'wb'))
        rows_from = np.asarray(got['rows'], np.int64)
    z_from, rows_from = columns._incumbent(pool, [rows_from])
    return Y, Q, k, pool, root, z_from, rows_from


def main_proof(pool, root, k, Q, z_from, rows_from):
    return columns._search_from(pool, root, k, Q, int(cover.SEARCH_NODE_LIMIT), z_from, rows_from)
