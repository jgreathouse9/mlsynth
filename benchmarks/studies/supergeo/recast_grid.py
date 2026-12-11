"""Budget-arm panels for the solver benchmark grid, from the Recast simulation study's data-generating process.

The process is mlsynth's port of the GeoLift simulation study (``simulate_recast_panel``, cited in
``SOURCES.md``): lognormal market baselines, a linear trend, a day-of-week season and AR(1) noise scaled by
each market's baseline. Scenario A1 is the base, A2 inflates one market's level fivefold, and A4 shortens
the panel to 30 design days. A3 is left out: it fixes the market count at 10, and the grid varies the
market count itself.

The construction of the three series is this study's, not the Recast study's: the KPI and the two covariates
are three independent draws of the same scenario over the same number of markets, with seeds that never
collide across panels. No effect is added; the design window is the scenario's pre-period and the held-out
window its post-period.
"""
import numpy as np

from mlsynth.utils.geox_helpers.simulate import simulate_recast_panel

SCENARIOS = ("A1", "A2", "A4")
SERIES = 3
MAX_SEED = 999_999


def series_seed(seed, j):
    """The generator seed of series ``j`` (0 the KPI, 1 and 2 the covariates) of panel ``seed``."""
    return 10 * seed + j + 7


def recast_panel(seed, n=28, scenario="A1", **_):
    """Design and held-out arrays, markets x days x series (KPI, two covariates), and each market's community
    (all zero: the Recast markets have none). Takes the place of ``covariate_paths.panel``, whose other
    arguments it ignores. Raises ``ValueError`` for a scenario outside ``SCENARIOS``, fewer than four
    markets, or a seed outside 0..``MAX_SEED``."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}, got {scenario!r}")
    if n < 4:
        raise ValueError(f"a panel needs at least four markets, got {n}")
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be in 0..{MAX_SEED}, got {seed}")
    series = []
    for j in range(SERIES):
        wide, _, _, pre = simulate_recast_panel(scenario, 0.0, series_seed(seed, j), n_control=n - 1)
        series.append(wide.to_numpy().T)
    X = np.stack(series, axis=2)
    return X[:, :pre], X[:, pre:], np.zeros(n, dtype=int)
