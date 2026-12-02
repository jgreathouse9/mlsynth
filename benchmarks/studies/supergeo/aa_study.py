"""A/A validation of PANGEO's inference (PANGEO_ROADMAP.md, phase 5f, item 6).

The protocol is Meridian GeoX's (Ye, Sinn, Li and Jiao, section 5.2; SOURCES.md): many A/A studies, no effect in any,
and for each study its own false-positive rate, reported as the median and quartiles across studies, not only
pooled. A study here is a set of markets and a window: n markets drawn from one source, a design window of TD periods
and the TP periods after it. The design is PANGEO's exact design on the design window (columns.solve_exact, Q = 2),
fixed before the coins; each A/A run is one fair coin per group, nothing added, and the study's rate is the share of
its runs that reject at ALPHA.

Sources:
  sim       strata_planted.panel (r = 4 AR(0.5) factors, loadings spread s = 1, noise sigma = 2), a fresh panel a study;
  geolift   basedata/geolift_market_data.csv (40 markets, 90 days), TD = 60, TP = 14;
  walmart   basedata/walmart_weekly_sales.csv (45 stores, 143 weeks), TD = 52, TP = 13.
For the two data panels a study draws n of the markets and a window start at random (seeded by the study).

Tests, each as PANGEO reports it:
  flip        the within-pair contrasts' sign-flip p-value (RandomizationInference.p_permutation); the inverted
              interval excludes zero exactly when this rejects;
  loo_t       zero outside the leave-one-out t interval (ci_lower, ci_upper);
  pair_t      zero outside the matched-pair t interval, att +- t_{K-1} se_pair;
  adid_flip   the augmented DiD p-value, from the sign-flip test on the ADID estimate (AttEstimate.p_value);
  adid_ts     zero outside the time-series normal interval att +- z se (the interval PANGEO reported before).

python -u aa_study.py <worktree> <log> <source> <study0> <studies> [runs]
"""
import os, sys, json
if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
    sys.path.insert(0, sys.argv[1])
import numpy as np
from scipy.stats import norm, t as tdist

ALPHA = 0.05
N_MARKETS = 32
TESTS = ("flip", "loo_t", "pair_t", "adid_flip", "adid_ts")
WINDOWS = {"sim": (52, 13), "geolift": (60, 14), "walmart": (52, 13)}
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))


def load(source):
    """(markets x periods) matrix of a data panel, rows in market order, columns in time order."""
    import pandas as pd
    if source == "geolift":
        d = pd.read_csv(os.path.join(_ROOT, "basedata", "geolift_market_data.csv"))
        return d.pivot(index="location", columns="date", values="Y").sort_index(axis=1).to_numpy(float)
    if source == "walmart":
        d = pd.read_csv(os.path.join(_ROOT, "basedata", "walmart_weekly_sales.csv"))
        return d.pivot(index="store", columns="week", values="sales").sort_index(axis=1).to_numpy(float)
    raise ValueError(f"Unknown data source {source!r}; expected 'geolift' or 'walmart'.")


def study_panel(source, study, *, data=None):
    """The study's (n x (TD + TP)) panel: a fresh simulated panel, or n markets and a window of a data panel."""
    TD, TP = WINDOWS[source]
    if source == "sim":
        from benchmarks.studies.supergeo import strata_planted as sp
        YD, YH, _ = sp.panel(N_MARKETS, study, 1.0, 2.0)
        return np.hstack([YD, YH[:, :TP]])
    Y = load(source) if data is None else data
    rng = np.random.default_rng(1_000_003 * (1 + study))
    rows = np.sort(rng.choice(Y.shape[0], size=N_MARKETS, replace=False))
    start = int(rng.integers(0, Y.shape[1] - (TD + TP) + 1))
    return Y[rows, start:start + TD + TP]


def design(Y, TD):
    """PANGEO's exact design on the design window: groups as (side_a, side_b) index tuples."""
    from mlsynth.utils.pangeo_helpers import columns
    g = columns.solve_exact(np.arange(Y.shape[0]), Y[:, :TD], 2)[0]
    return [(tuple(int(u) for u in x["side_a"]), tuple(int(u) for u in x["side_b"])) for x in g]


def records(Y, groups, coins, TD):
    """effects._pair_records' layout for one coin draw: each pair weighs its market count."""
    recs = []
    for (a, b), f in zip(groups, coins):
        t, c = (a, b) if f else (b, a)
        recs.append({"YT_pre": Y[list(t), :TD].mean(0), "YC_pre": Y[list(c), :TD].mean(0),
                     "YT_post": Y[list(t), TD:].mean(0), "YC_post": Y[list(c), TD:].mean(0),
                     "weight": float(len(t) + len(c))})
    return recs


def rejections(recs, *, alpha=ALPHA):
    """Each test's verdict on one A/A run (True = rejects no effect)."""
    from mlsynth.utils.pangeo_helpers import effects
    ri = effects._randomization_inference("program", recs, alpha, rng=np.random.default_rng(0))
    ad = effects._aggregate("program", recs, alpha, True, True, rng=np.random.default_rng(1))
    K = len(recs)
    q = float(tdist.ppf(1 - alpha / 2, K - 1)) if K > 1 else np.inf
    return {"flip": ri.p_permutation <= alpha,
            "loo_t": not (ri.ci_lower <= 0.0 <= ri.ci_upper),
            "pair_t": abs(ri.att) > q * ri.se_pair,
            "adid_flip": ad.p_value <= alpha,
            "adid_ts": abs(ad.att) > float(norm.ppf(1 - alpha / 2)) * ad.se}


def run_study(source, study, runs, *, data=None):
    """One study: its design, then ``runs`` coin draws; the share of draws each test rejects."""
    TD, _ = WINDOWS[source]
    Y = study_panel(source, study, data=data)
    groups = design(Y, TD)
    rng = np.random.default_rng(77 + study)
    counts = dict.fromkeys(TESTS, 0)
    for _ in range(runs):
        coins = rng.integers(0, 2, len(groups)).astype(bool)
        for k, v in rejections(records(Y, groups, coins, TD)).items():
            counts[k] += bool(v)
    return {"source": source, "study": study, "pairs": len(groups), "runs": runs,
            **{k: counts[k] / runs for k in TESTS}}


def summarize(rows):
    """Per source and test: median, quartiles and mean of the studies' false-positive rates."""
    out = {}
    for src in sorted({r["source"] for r in rows}):
        sel = [r for r in rows if r["source"] == src]
        out[src] = {"studies": len(sel), "pairs": float(np.median([r["pairs"] for r in sel]))}
        for k in TESTS:
            x = np.array([r[k] for r in sel])
            out[src][k] = (float(np.median(x)), float(np.quantile(x, 0.25)), float(np.quantile(x, 0.75)),
                           float(x.mean()))
    return out


if __name__ == "__main__":  # pragma: no cover - the study run
    if sys.argv[2] == "--summary":
        rows = [json.loads(l) for f in sys.argv[3:] for l in open(f)]
        for src, v in summarize(rows).items():
            print(f"{src:8s} studies {v['studies']} median pairs {v['pairs']:.0f} | " + " | ".join(
                f"{k} {m:.3f} [{lo:.3f}, {hi:.3f}] mean {mu:.3f}" for k, (m, lo, hi, mu) in
                ((k, v[k]) for k in TESTS)))
    else:
        log, source, s0, n = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
        runs = int(sys.argv[6]) if len(sys.argv) > 6 else 100
        data = None if source == "sim" else load(source)
        with open(log, "a", buffering=1) as fh:
            for st in range(s0, s0 + n):
                fh.write(json.dumps(run_study(source, st, runs, data=data)) + "\n")
