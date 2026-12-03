"""Why a few A/A design solves take minutes (the A/A study, PANGEO_ROADMAP.md, phase 5f, item 6, and its follow-up
"Design time of the A/A studies").

On aa_study.py's studies (32 markets, Q = 2, columns.solve_exact on the design window), the GeoLift studies' design
time has a heavy tail: a median of 0.12 s, but 5 of 40 between 11 and 221 s. Walmart and the simulated studies stay
under 1.3 s. Each subcommand below is one measurement the write-up rests on, logged a line at a time (one JSON object a
line), single-threaded, with numba compiled before the first timing.

  times     design time and enumeration time on studies 0..n-1 of every source;
  diag      solve_exact's diagnostics on named GeoLift studies: search nodes, root LP value, root gap, groups left;
  knobs     the same studies with each market rescaled to mean one (scale), with each market's day-of-week profile
            removed (dow), and both; the certify budget capped at 2,000,000 nodes;
  shape     per study: the share of the design window's centred variance in the first and second singular
            components, the share the day-of-week profiles explain, and the spacing of the markets' first-component
            amplitudes against each market's residual norm;
  toy       a panel with a known structure: Y_i(t) = 10 + a_i' S(t) + sigma e_i(t), S rank shared weekly shapes, a_i
            lognormal sizes times N(1, 0.3) loadings; sigma and rank are the dials; root gap and search nodes read out.

python -u design_time_rca.py <worktree> <subcommand> <log> [args]
  times <n>      diag <study> ...      knobs <study> ...      shape <n>      toy
"""
import os, sys, json, time, itertools
if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
    sys.path.insert(0, sys.argv[1])
import numpy as np

from benchmarks.studies.supergeo import aa_study as aa

CERTIFY_CAP = 2_000_000
TOY_N, TOY_T = 32, 60


def remove_day_of_week(Y):
    """Each market's series with its own day-of-week profile taken out (its overall mean kept): column t belongs to
    weekday t mod 7, and that weekday's mean minus the market's mean is subtracted."""
    Y = np.asarray(Y, dtype=float)
    Z = Y.copy()
    for k in range(7):
        Z[:, k::7] -= Y[:, k::7].mean(1, keepdims=True) - Y.mean(1, keepdims=True)
    return Z


def rescale(Y):
    """Each market divided by its own mean."""
    Y = np.asarray(Y, dtype=float)
    return Y / Y.mean(1, keepdims=True)


def root_gap(diag):
    """The root LP's gap below the returned design's cost, in percent."""
    ov, lp = float(diag["objective_value"]), float(diag["lp_value"])
    return (ov - lp) / ov * 100.0


def shape(Y):
    """The design window's structure: first and second singular components' shares of the centred variance, the
    share the day-of-week profiles explain, and the median spacing of the sorted first-component amplitudes over the
    markets' mean residual norm (residual after the first component)."""
    Y = np.asarray(Y, dtype=float)
    Yc = Y - Y.mean(1, keepdims=True)
    U, s, Vt = np.linalg.svd(Yc, full_matrices=False)
    share = s ** 2 / (s ** 2).sum()
    Z = remove_day_of_week(Y); Zc = Z - Z.mean(1, keepdims=True)
    a = U[:, 0] * s[0]
    R = Yc - np.outer(a, Vt[0])
    noise = float(np.sqrt((R ** 2).sum(1)).mean())
    return dict(first=float(share[0]), second=float(share[1] if share.size > 1 else 0.0),
                dow=float(1.0 - (Zc ** 2).sum() / (Yc ** 2).sum()),
                spacing_over_noise=float(np.median(np.diff(np.sort(a * np.sign(a.mean())))) / noise))


def toy_panel(seed, sigma, rank, n=TOY_N, T=TOY_T):
    """Y_i(t) = 10 + a_i' S(t) + sigma e_i(t): ``rank`` shared weekly shapes S, market loadings a_i = size x N(1, 0.3)."""
    rng = np.random.default_rng(seed)
    week = rng.normal(size=(rank, 7))
    S = np.tile(week, (1, T // 7 + 1))[:, :T]
    a = rng.lognormal(0.0, 0.5, size=(n, 1)) * rng.normal(1.0, 0.3, size=(n, rank))
    return 10.0 + a @ S + sigma * rng.normal(size=(n, T))


def _solve(Y, **kw):  # pragma: no cover - the study runs
    from mlsynth.utils.pangeo_helpers import columns
    t = time.perf_counter()
    groups, diag = columns.solve_exact(np.arange(Y.shape[0]), Y, 2, **kw)
    return groups, diag, time.perf_counter() - t


def _warm():  # pragma: no cover - the study runs
    _solve(aa.study_panel("sim", 999)[:, :52])


def main(argv):  # pragma: no cover - the study runs
    import warnings
    warnings.filterwarnings("ignore")
    cmd, log, args = argv[2], argv[3], argv[4:]
    _warm()
    with open(log, "a", buffering=1) as fh:
        out = lambda **r: fh.write(json.dumps(r) + "\n")
        if cmd == "times":
            from mlsynth.utils.pangeo_helpers import effects
            for src in ("geolift", "walmart", "sim"):
                TD, _ = aa.WINDOWS[src]
                data = None if src == "sim" else aa.load(src)
                for st in range(int(args[0])):
                    Y = aa.study_panel(src, st, data=data)
                    groups, d, sec = _solve(Y[:, :TD])
                    pairs = [(tuple(int(u) for u in g["side_a"]), tuple(int(u) for u in g["side_b"])) for g in groups]
                    A = np.stack([Y[list(p)].mean(0) for p, _ in pairs]); B = np.stack([Y[list(q)].mean(0) for _, q in pairs])
                    S = np.array(list(itertools.product((False, True), repeat=len(pairs))))
                    t = time.perf_counter()
                    T_ = np.where(S[:, :, None], A[None], B[None]); C_ = np.where(S[:, :, None], B[None], A[None])
                    att = np.abs(effects._adid_att_batch(T_.mean(1), C_.mean(1), TD, True, True))
                    _ = (att[None, :] >= att[:, None] - 1e-12).mean(1)
                    out(source=src, study=st, pairs=len(pairs), design_seconds=round(sec, 4),
                        enumerate_ms=round((time.perf_counter() - t) * 1000, 2), search_nodes=int(d["search_nodes"]))
        elif cmd in ("diag", "knobs"):
            data = aa.load("geolift")
            arms = {"raw": lambda Y: Y} if cmd == "diag" else \
                {"raw": lambda Y: Y, "scale": rescale, "dow": remove_day_of_week,
                 "both": lambda Y: remove_day_of_week(rescale(Y))}
            kw = {} if cmd == "diag" else {"certify_node_limit": CERTIFY_CAP}
            for st in (int(x) for x in args):
                Y0 = aa.study_panel("geolift", st, data=data)[:, :aa.WINDOWS["geolift"][0]]
                for name, f in arms.items():
                    _, d, sec = _solve(f(Y0), **kw)
                    out(study=st, arm=name, seconds=round(sec, 2), search_nodes=int(d["search_nodes"]),
                        root_gap=round(root_gap(d), 2), groups_left=int(d["columns_solved"]), status=d["status"],
                        certify_nodes=d.get("certify_nodes"), lp_seconds=round(float(d["lp_seconds"]), 3),
                        score_seconds=round(float(d["score_seconds"]), 3))
        elif cmd == "shape":
            for src in ("geolift", "walmart", "sim"):
                TD, _ = aa.WINDOWS[src]
                data = None if src == "sim" else aa.load(src)
                for st in range(int(args[0])):
                    out(source=src, study=st, **{k: round(v, 4) for k, v in
                                                 shape(aa.study_panel(src, st, data=data)[:, :TD]).items()})
        elif cmd == "toy":
            for rank in (1, 3):
                for sigma in (2.0, 0.5, 0.2, 0.05):
                    for seed in range(5):
                        Y = toy_panel(seed, sigma, rank)
                        _, d, sec = _solve(Y, certify_node_limit=CERTIFY_CAP)
                        out(rank=rank, sigma=sigma, seed=seed, first_share=round(shape(Y)["first"], 3),
                            root_gap=round(root_gap(d), 2), search_nodes=int(d["search_nodes"]),
                            seconds=round(sec, 2), status=d["status"])
        else:
            raise ValueError(f"Unknown subcommand {cmd!r}.")


if __name__ == "__main__":  # pragma: no cover - the study runs
    main(sys.argv)
