"""Semi-synthetic weekly DMA sales: public market sizes, simulated dynamics with the parameter values below (the
paper's appendix "Semi-Synthetic Sales", eq. salesgen and its table).

log Y_gt = log mu_g + b_g s_t + tau_g (t - tbar)/52 + lam_g f_t + c r_{D(g),t} + e_gt

  mu_g     one dollar of mean weekly sales per TV home (Nielsen TV homes, public)
  s_t      common path: trend 0.066/yr + four annual harmonics + AR(1) (rho 0.78, sd 0.097)
           + white event spikes: in a week with probability 0.30, 0.31 t(4) (unit-variance t), otherwise N(0, 0.027^2)
  b_g      N(1, 0.17^2), each market's response to the common path
  tau_g    N(0, 0.016^2) per year, each market's own trend
  f1, f2   national AR(1) factors, rho 0.41, unit variance; loadings N(0, 0.027^2) and N(0, 0.013^2)
  r_D      one AR(1) factor per Census division, rho 0.33, unit variance; c = 0.018
  e_gt     AR(1), rho 0.10, Student t(8) shocks, stationary sd 0.049 (TV_g / median TV)^-0.09 exp(N(0, 0.28^2))
"""
import numpy as np

P = 52.1775
HARM = [(-0.0144, 0.0423), (-0.0023, 0.0823), (-0.0786, -0.0562), (-0.0159, -0.0435)]   # (cos, sin) k = 1..4
TREND, RHO_M, SD_M, P_EVENT, SD_EVENT, SD_CALM = 0.066, 0.78, 0.097, 0.30, 0.31, 0.027
SD_B, SD_TAU, RHO_F, SD_LAM, SD_LAM2, RHO_R, C_DIV = 0.17, 0.016, 0.41, 0.027, 0.013, 0.33, 0.018
RHO_E, SD_E, ELAS_E, DISP_E, DF_E = 0.10, 0.049, -0.09, 0.28, 8.0


def ar1(rng, rho, T, n=1, df=None):
    draw = (lambda *sz: rng.standard_normal(sz)) if df is None else \
        (lambda *sz: rng.standard_t(df, sz) / np.sqrt(df / (df - 2)))
    x = np.empty((n, T)); x[:, 0] = draw(n)
    sh = np.sqrt(1 - rho ** 2) * draw(n, T)
    for t in range(1, T):
        x[:, t] = rho * x[:, t - 1] + sh[:, t]
    return x


def common_path(rng, T):
    t = np.arange(T)
    s = TREND * t / 52.0
    for k, (a, b) in enumerate(HARM, start=1):
        s = s + a * np.cos(2 * np.pi * k * t / P) + b * np.sin(2 * np.pi * k * t / P)
    s = s + SD_M * ar1(rng, RHO_M, T)[0]
    event = rng.random(T) < P_EVENT
    big = rng.standard_t(4.0, T) / np.sqrt(2.0)
    return s + np.where(event, SD_EVENT * big, SD_CALM * rng.standard_normal(T))


def simulate(tv, division, T, seed):
    """Weekly sales (n x T) for markets of TV homes ``tv`` (thousands) in Census divisions ``division``."""
    rng = np.random.default_rng(seed)
    tv = np.asarray(tv, float); n = tv.size
    s = common_path(rng, T); s = s - s.mean()
    t = np.arange(T); tc = (t - t.mean()) / 52.0
    b = 1 + SD_B * rng.standard_normal(n)
    tau = SD_TAU * rng.standard_normal(n)
    f = ar1(rng, RHO_F, T, 2); lam = rng.standard_normal((n, 2)) * np.array([SD_LAM, SD_LAM2])
    divs, di = np.unique(np.asarray(division), return_inverse=True)
    r = ar1(rng, RHO_R, T, len(divs))
    sd_e = SD_E * (tv / np.median(tv)) ** ELAS_E * np.exp(DISP_E * rng.standard_normal(n))
    e = sd_e[:, None] * ar1(rng, RHO_E, T, n, df=DF_E)
    logy = np.log(tv)[:, None] + np.outer(b, s) + np.outer(tau, tc) + lam @ f + C_DIV * r[di] + e
    return np.exp(logy), dict(s=s, b=b, tau=tau, lam=lam)
