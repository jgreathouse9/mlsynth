"""Why PANGEO's augmented DiD intervals rejected a true null 7 to 16% of the time at 5% (PANGEO_ROADMAP.md, phase
5f, item 4), and what holds instead.

The panel is strata_planted.py's: n markets in n / 4 planted groups of four on r AR(1) factors (coefficient 0.5),
loadings c_g +- s d_g on side a and c_g +- s d'_g on side b, N(0, sigma^2) noise; a design window of TD = 52 periods,
then TP = 13 post periods and 39 held-out ones. No effect anywhere. Three designs on each panel, Q = 2:

  planted   the planted groups (not chosen on the data);
  exactD    columns.solve_exact on the design window, the window the regression is then fitted on (PANGEO's case);
  exactH    columns.solve_exact on the 39 held-out periods, which the regression never sees.

For each design and coin draw (one fair coin per group, equal group weights), the program ADID of
effects._adid on the design window and the post periods, and:

  z         the shipped test, |att| > z_{0.975} se;
  lag0_t    the same with the residual variance at lag 0 and a t(TD - 3) critical value (the paper's small-sample
            advice, p. 7);
  flip      the sign-flip test whose statistic is the ADID estimate: every coin outcome of the design, the ADID
            refitted under each (effects._adid_att_batch), p the share at least as far from zero.

The oracle. The population projection coefficient of the treated aggregate on the control one, for that design and
coin draw, from a 20,000-period run of the same loadings. With it the estimate splits exactly into
att = A + B: A the post-period mean of the true error (what Sigma_2 estimates) and B minus the post-period regressor
mean times the coefficient error (what Sigma_1 estimates). Also logged: the true error's variance in the design
window and in the post periods (v_pre, v_post), and its lag-1 autocorrelation.

python -u adid_rca.py <worktree> <log> <n> <sigma> <s> <panel0> <panels> <coins>
"""
import os, sys, json, itertools
if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
    sys.path.insert(0, sys.argv[1])
import numpy as np
from scipy.stats import norm, t as tdist

from benchmarks.studies.supergeo import strata_planted as sp

TD, TP, TH, R, BURN = sp.TD, sp.TP, sp.TH, sp.r, sp.BURN
ORACLE_T = 20_000


def panel(n, seed, s, sigma):
    """strata_planted.panel's draws: (Y over TD + TH periods, loadings, planted groups as (side_a, side_b))."""
    if n < 4 or n % 4:
        raise ValueError("n must be a positive multiple of 4")
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((R, TD + TH + BURN)); F = np.zeros_like(e)
    for t in range(1, F.shape[1]):
        F[:, t] = 0.5 * F[:, t - 1] + e[:, t]
    F = F[:, BURN:]
    G = n // 4
    c, d, d2 = (rng.standard_normal((G, R)) for _ in range(3))
    lam = np.empty((n, R))
    lam[0::4], lam[1::4] = c + s * d, c - s * d
    lam[2::4], lam[3::4] = c + s * d2, c - s * d2
    perm = rng.permutation(n)
    lam_p = np.empty_like(lam); lam_p[perm] = lam
    Y = lam_p @ F + sigma * rng.standard_normal((n, TD + TH))
    planted = [((int(perm[4 * g]), int(perm[4 * g + 1])), (int(perm[4 * g + 2]), int(perm[4 * g + 3])))
               for g in range(G)]
    return Y, lam_p, planted


def aggregate_weights(n, groups, coins):
    """Market weights of the treated and control aggregates: each group weighs 1 / G, split over its half."""
    G = len(groups); wT = np.zeros(n); wC = np.zeros(n)
    for (a, b), f in zip(groups, coins):
        t, c = (a, b) if f else (b, a)
        wT[list(t)] += 1.0 / (len(t) * G); wC[list(c)] += 1.0 / (len(c) * G)
    return wT, wC


def population_beta(lam, wT, wC, sigma, *, length=ORACLE_T, seed=0):
    """Population projection (intercept, slope) of the treated aggregate on the control aggregate."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((R, length + 200)); F = np.zeros_like(e)
    for t in range(1, F.shape[1]):
        F[:, t] = 0.5 * F[:, t - 1] + e[:, t]
    F = F[:, 200:]
    yT = (wT @ lam) @ F + sigma * np.linalg.norm(wT) * rng.standard_normal(length)
    yC = (wC @ lam) @ F + sigma * np.linalg.norm(wC) * rng.standard_normal(length)
    return np.linalg.lstsq(np.column_stack([np.ones(length), yC]), yT, rcond=None)[0]


def flip_pvalue(Y, groups, coins, n_pre):
    """p of no effect from the sign-flip test on the ADID estimate, over every coin outcome of the design."""
    from mlsynth.utils.pangeo_helpers import effects
    A = np.stack([Y[list(a)].mean(0) for a, _ in groups]); B = np.stack([Y[list(b)].mean(0) for _, b in groups])
    S = np.array(list(itertools.product((False, True), repeat=len(groups))))
    def series(F):
        T = np.where(F[:, :, None], A[None], B[None]); C = np.where(F[:, :, None], B[None], A[None])
        return T.mean(1), C.mean(1)
    obs = effects._adid_att_batch(*series(np.asarray(coins, bool)[None]), n_pre, True, True)[0]
    null = np.abs(effects._adid_att_batch(*series(S), n_pre, True, True))
    return float(np.mean(null >= abs(obs) - 1e-9 * (1 + abs(obs)))), float(obs)


def draw(Y, lam, groups, coins, sigma, seed):
    """One design and coin draw: the record logged per line."""
    from mlsynth.utils.pangeo_helpers import effects
    n = Y.shape[0]
    wT, wC = aggregate_weights(n, groups, coins)
    YD, YP = Y[:, :TD], Y[:, TD:TD + TP]
    YT = np.concatenate([wT @ YD, wT @ YP]); YC = np.concatenate([wC @ YD, wC @ YP])
    r = effects._adid(YT, YC, TD, TP, True, True, 0.05)
    b = population_beta(lam, wT, wC, sigma, seed=seed)
    bpop = np.array([b[0], b[1], 0.0])                                   # no trend in the panel
    T = TD + TP
    X = np.column_stack([np.ones(T), YC, np.arange(T, dtype=float)])
    e_true = YT - X @ bpop
    bhat = np.linalg.lstsq(X[:TD], YT[:TD], rcond=None)[0]
    ehat = YT[:TD] - X[:TD] @ bhat
    _, Rq = np.linalg.qr(X[:TD]); zz = np.linalg.solve(Rq.T, X[TD:].mean(0))
    om0 = float(ehat @ ehat / (TD - 3))
    se0 = float(np.sqrt(om0 * (zz @ zz + 1.0 / TP)))
    p_flip, att_b = flip_pvalue(Y[:, :T], groups, coins, TD)
    return dict(att=r["att"], att_batch=att_b, se=r["se"], se_lag0=se0, p_flip=p_flip,
                A=float(e_true[TD:].mean()), B=float(-X[TD:].mean(0) @ (bhat - bpop)),
                om=effects._lr_variance(ehat, 3), pt=float(zz @ zz), v_pre=float(np.mean(e_true[:TD] ** 2)),
                v_post=float(np.mean(e_true[TD:] ** 2)), ac1=float(np.corrcoef(e_true[:-1], e_true[1:])[0, 1]))


def designs(Y, planted, n):
    from mlsynth.utils.pangeo_helpers import columns
    out = {"planted": planted}
    for name, W in (("exactD", Y[:, :TD]), ("exactH", Y[:, TD + TP:])):
        g = columns.solve_exact(np.arange(n), W, 2)[0]
        out[name] = [(tuple(int(u) for u in x["side_a"]), tuple(int(u) for u in x["side_b"])) for x in g]
    return out


def summarize(rows, alpha=0.05):
    """Per design: draws, sizes of the three tests and the oracle ratios."""
    z, tq = norm.ppf(1 - alpha / 2), tdist.ppf(1 - alpha / 2, TD - 3)
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        R_ = {k: np.array([r[k] for r in rows if r["arm"] == arm]) for k in rows[0] if k != "arm"}
        att = R_["att"]
        out[arm] = dict(draws=int(att.size), size_z=float(np.mean(np.abs(att) > z * R_["se"])),
                        size_lag0_t=float(np.mean(np.abs(att) > tq * R_["se_lag0"])),
                        size_flip=float(np.mean(R_["p_flip"] <= alpha)),
                        var_ratio=float(np.mean(att ** 2) / np.mean(R_["se"] ** 2)),
                        sigma2_ratio=float(np.mean(R_["A"] ** 2) / np.mean(R_["om"] / TP)),
                        sigma1_ratio=float(np.mean(R_["B"] ** 2) / np.mean(R_["om"] * R_["pt"])),
                        v_pre=float(R_["v_pre"].mean()), v_post=float(R_["v_post"].mean()), ac1=float(R_["ac1"].mean()))
    return out


def main(argv):  # pragma: no cover - the study run
    log, n, sigma, s, p0, panels, coins = argv[2], int(argv[3]), float(argv[4]), float(argv[5]), int(argv[6]), \
        int(argv[7]), int(argv[8])
    with open(log, "a", buffering=1) as fh:
        for p in range(p0, p0 + panels):
            Y, lam, planted = panel(n, p, s, sigma)
            rng = np.random.default_rng(10_000 + p)
            for name, groups in designs(Y, planted, n).items():
                for c in range(coins):
                    coins_ = rng.integers(0, 2, len(groups)).astype(bool)
                    row = draw(Y, lam, groups, coins_, sigma, seed=p * 1000 + c * 10 + len(name))
                    fh.write(json.dumps(dict(arm=name, panel=p, n=n, sigma=sigma, s=s, **row)) + "\n")


if __name__ == "__main__":  # pragma: no cover - the study run
    if len(sys.argv) > 2 and sys.argv[2] == "--summary":
        rows = [json.loads(l) for f in sys.argv[3:] for l in open(f)]
        for key in sorted({(r["n"], r["sigma"], r["s"]) for r in rows}):
            sel = [r for r in rows if (r["n"], r["sigma"], r["s"]) == key]
            for arm, v in summarize(sel).items():
                print(f"n {key[0]} sigma {key[1]} s {key[2]} {arm:8s} " + " ".join(
                    f"{k} {x:.3f}" if isinstance(x, float) else f"{k} {x}" for k, x in v.items()))
    else:
        main(sys.argv)
