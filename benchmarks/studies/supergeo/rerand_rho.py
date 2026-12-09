"""Does rerandomization pay on real panels? rho, and the RMSE a balance check would buy (roadmap phase 5,
"Rerandomization, measured before building").

`rerand_signflip.py` found the gain is rho's: keeping 5% of the coin outcomes with the smallest pre-period imbalance
cuts the estimate's RMSE by 2 to 10% at rho = 0, 14 to 21% at rho = 0.5 and by half at rho = 0.9. This study measures
rho, and the RMSE ratio itself, on PANGEO designs of public panels.

A study draws N_MARKETS markets and a window of a source (as `aa_study.study_panel`), designs it on the design window
with PANGEO's exact design (`columns.solve_exact`, Q = 1 or 2), and takes each group k's untreated DiD contrast on the
test window, h_k = (mean post a - mean pre a) - (mean post b - mean pre b) (`effects._pair_did_contrasts` with side a
treated). The coins give the estimate's error sum_k w_k s_k h_k. Two balance checks a design could run, each from the
design window alone:

  level    g_k = mean a - mean b over the design window (Trimmed Match Design's check on pre-period response);
  placebo  g_k = the same DiD contrast as h_k with the design window's last TP periods as a placebo test window.

Over fair coins, the correlation between sum w s g and sum w s h is

    rho = sum_k w_k^2 g_k h_k / sqrt(sum_k w_k^2 g_k^2 * sum_k w_k^2 h_k^2),

read on the design. `rerand_signflip`'s model has its rho pair by pair (g_k / x_k and h_k / x_k share it, x_k the
pair's size), so it is also read that way: the correlation over a study's groups of g_k / x_k and h_k / x_k, x_k the
group's design-window total. The two differ when one group dominates: on Trimmed Match's geos one pair can hold most
of sum w s g and of sum w s h, so the coin-level rho is high while the coins a check keeps cancel that pair's g with
many small pairs whose h does not follow. The RMSE ratio, which needs no model, decides. It is the root mean
square of sum w s h over the kept outcomes (`rerand_signflip.accepted`, the 5% with the smallest |sum w s g|)
over that over every outcome, by enumeration. Weights: PANGEO's (each group's market count) and size (each
group's design-window total).

python -I rerand_rho.py <worktree> <log> <source> <study0> <studies>
python -I rerand_rho.py <worktree> summary <log>...   (the table in the roadmap)
"""
import os, sys, json, time
if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
    sys.path.insert(0, sys.argv[1])
import numpy as np

N_MARKETS = 32
SHARES = (0.05, 0.2)
WINDOWS = {"geolift": (60, 14), "walmart": (52, 13), "tmd": (84, 28)}
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))


def load(source):
    """(markets x periods) matrix of a data panel."""
    import pandas as pd
    if source in ("geolift", "walmart"):
        from benchmarks.studies.supergeo import aa_study
        return aa_study.load(source)
    if source == "tmd":
        from benchmarks.reference.clone_trimmed_match import ensure_clone
        d = pd.read_csv(ensure_clone() / "trimmed_match" / "example_datasets" / "example_data_for_design.csv")
        return d.pivot(index="geo", columns="date", values="response").sort_index(axis=1).to_numpy(float)
    raise ValueError(f"Unknown data source {source!r}; expected 'geolift', 'walmart' or 'tmd'.")


def study_panel(Y, source, study):
    """N_MARKETS markets and a window of TD + TP periods, seeded by the study."""
    TD, TP = WINDOWS[source]
    rng = np.random.default_rng(1_000_003 * (1 + study))
    rows = np.sort(rng.choice(Y.shape[0], size=N_MARKETS, replace=False))
    start = int(rng.integers(0, Y.shape[1] - (TD + TP) + 1))
    return Y[rows, start:start + TD + TP]


def did(Y, a, b, pre, post):
    """(mean post a - mean pre a) - (mean post b - mean pre b), each side's markets averaged."""
    ya, yb = Y[list(a)].mean(0), Y[list(b)].mean(0)
    return float((ya[post].mean() - ya[pre].mean()) - (yb[post].mean() - yb[pre].mean()))


def contrasts(Y, groups, TD, TP):
    """Per group: h (test-window DiD), g_level, g_placebo, the market count and the design-window total."""
    T = Y.shape[1]
    pre, post = np.arange(TD), np.arange(TD, T)
    ppre, ppost = np.arange(TD - TP), np.arange(TD - TP, TD)
    rows = []
    for a, b in groups:
        rows.append((did(Y, a, b, pre, post),
                     float(Y[list(a), :TD].mean() - Y[list(b), :TD].mean()),
                     did(Y, a, b, ppre, ppost),
                     float(len(a) + len(b)), float(Y[list(a) + list(b), :TD].sum())))
    return np.asarray(rows)


def rho(w, g, h):
    """Corr over fair coins of sum w s g and sum w s h."""
    num = np.sum(w * w * g * h)
    den = np.sqrt(np.sum(w * w * g * g) * np.sum(w * w * h * h))
    return float(num / den) if den > 0 else float("nan")


def rmse_ratio(w, g, h, share):
    """RMS of sum w s h over the kept coin outcomes, over its RMS over all of them."""
    from benchmarks.studies.supergeo import inference_signflip as isf, rerand_signflip as rs
    signs = isf.all_signs(w.size)
    err = signs @ (w * h)
    keep = rs.accepted(w, g, share)
    return float(np.sqrt(np.mean(err[keep] ** 2) / np.mean(err ** 2)))


def run_study(Y, source, study, Q):
    from mlsynth.utils.pangeo_helpers import columns
    TD, TP = WINDOWS[source]
    P = study_panel(Y, source, study)
    t = time.perf_counter()
    g, _ = columns.solve_exact(np.arange(P.shape[0]), P[:, :TD], Q)
    seconds = time.perf_counter() - t
    groups = [(tuple(int(u) for u in x["side_a"]), tuple(int(u) for u in x["side_b"])) for x in g]
    C = contrasts(P, groups, TD, TP)
    h, gl, gp, cnt, tot = C.T
    out = dict(source=source, study=study, Q=Q, K=len(groups), design_seconds=round(seconds, 3))
    for wname, w in (("count", cnt / cnt.sum()), ("size", tot / tot.sum())):
        for gname, gg in (("level", gl), ("placebo", gp)):
            out[f"rho_{wname}_{gname}"] = rho(w, gg, h)
            if wname == "count":
                out[f"pair_rho_{gname}"] = float(np.corrcoef(gg / tot, h / tot)[0, 1])
            for s in SHARES:
                out[f"rmse_{wname}_{gname}_{s}"] = rmse_ratio(w, gg, h, s)
    return out


def main(log, source, study0, studies):
    Y = load(source)
    with open(log, "a", buffering=1) as fh:
        for study in range(study0, study0 + studies):
            for Q in (1, 2):
                fh.write(json.dumps(run_study(Y, source, study, Q)) + "\n")


def summarize(paths):
    """Per source and Q: the median per-pair and coin-level rho, and for each weight and check the RMSE ratio at each
    kept share as the median over studies and as sqrt(mean of the squared ratios), the expected relative MSE."""
    rows = [json.loads(line) for p in paths for line in open(p)]
    out = []
    for src in sorted({r["source"] for r in rows}):
        for Q in (1, 2):
            sel = [r for r in rows if r["source"] == src and r["Q"] == Q]
            if not sel:
                continue
            med = lambda k: float(np.nanmedian([r[k] for r in sel]))
            out.append(f"{src} Q={Q}: {len(sel)} studies, K median {med('K'):.0f}; pair rho level "
                       f"{med('pair_rho_level'):.2f} placebo {med('pair_rho_placebo'):.2f}")
            for wname in ("count", "size"):
                for gname in ("level", "placebo"):
                    parts = [f"coin rho {med(f'rho_{wname}_{gname}'):.2f}"]
                    for sh in SHARES:
                        x = np.array([r[f"rmse_{wname}_{gname}_{sh}"] for r in sel])
                        parts.append(f"keep {sh:.0%}: median {np.median(x):.3f}, rms {np.sqrt(np.mean(x ** 2)):.3f}")
                    out.append(f"  {wname} weights, {gname} check: " + "; ".join(parts))
    return "\n".join(out)


if __name__ == "__main__":
    if sys.argv[2] == "summary":
        print(summarize(sys.argv[3:]))
    else:
        main(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
