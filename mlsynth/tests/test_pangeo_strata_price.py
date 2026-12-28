"""PANGEO with imposed strata and ``compare_unstratified=True``: the price of the strata, from one fit.

The arm is designed as asked (pairs inside the strata) and again across all its markets, with every other setting
the same and Q the one the stratified design used. ``results.strata_price[arm]`` reports both designs' in-sample cost
(the design objective on the estimation window), their cost on the held-out window, their pair counts, the mean
program minimum detectable effect of each when power is computed, and the gap the unstratified design's search
certified. The design returned is the stratified one."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers.parallelism import gap_variance
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import PangeoExcludedUnitWarning, StrataPriceReport


def _panel(n=12, T=30, seed=0, arms=("A",)):
    df = make_seasonal_sales_panel(units_per_arm=n, arms=arms, T=T, seed=seed)
    df["region"] = df["unit"].map(lambda u: "north" if int(u[1:]) < n // 2 else "south")
    return df


def _fit(df, **kw):
    cfg = {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "max_supergeo_size": 2,
           "compute_power": False, "display_graphs": False}
    cfg.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PangeoExcludedUnitWarning)
        return PANGEO(cfg).fit()


def _costs(res, arm, n_E, T):
    e, b = slice(0, n_E), slice(n_E, T)
    pairs = res.arm_designs[arm].pairs
    return (sum(gap_variance(p.treatment_mean[e], p.control_mean[e]) for p in pairs),
            sum(gap_variance(p.treatment_mean[b], p.control_mean[b]) for p in pairs))


def test_the_price_report_holds_both_designs_costs():
    """The two designs priced are those made on the first 70% of the periods, which ``refit_design=False`` returns."""
    df = _panel()
    res = _fit(df, strata="region", compare_unstratified=True, refit_design=False)
    rep = res.strata_price["A"]
    assert isinstance(rep, StrataPriceReport) and rep.q == 2
    plain = _fit(df, compute_power=True, refit_design=False)
    s_in, s_out = _costs(res, "A", 21, 30)
    u_in, u_out = _costs(plain, "A", 21, 30)
    assert rep.stratified_cost == pytest.approx(s_in, rel=1e-9)
    assert rep.stratified_holdout_cost == pytest.approx(s_out, rel=1e-9)
    assert rep.unstratified_cost == pytest.approx(u_in, rel=1e-9)
    assert rep.unstratified_holdout_cost == pytest.approx(u_out, rel=1e-9)
    assert rep.stratified_pairs == len(res.arm_designs["A"].pairs)
    assert rep.unstratified_pairs == len(plain.arm_designs["A"].pairs)
    assert rep.unstratified_cost <= rep.stratified_cost * (1 + 1e-9), "the unstratified optimum costs more"
    assert rep.stratified_mde_pct is None and rep.unstratified_mde_pct is None
    assert res.metadata["strata_price"]["A"]["unstratified_cost"] == rep.unstratified_cost


def test_the_design_returned_is_the_stratified_one():
    df = _panel()
    a = _fit(df, strata="region", compare_unstratified=True)
    b = _fit(df, strata="region")
    pairs = lambda r: {frozenset((frozenset(p.treatment), frozenset(p.control))) for p in r.arm_designs["A"].pairs}
    assert pairs(a) == pairs(b)


def test_every_arm_gets_its_price():
    res = _fit(_panel(arms=("A", "B")), strata="region", compare_unstratified=True)
    assert set(res.strata_price) == {"A", "B"}


def test_with_power_both_mdes_are_reported():
    # 26 markets give 8 stratified and 7 unstratified pairs. With 5 pairs or fewer the sign-flip test cannot reject
    # at alpha 0.05, both MDEs are infinite, and the equalities below would compare infinity with infinity.
    res = _fit(_panel(n=26), strata="region", compare_unstratified=True, compute_power=True)
    rep = res.strata_price["A"]
    assert np.isfinite(rep.stratified_mde_pct) and np.isfinite(rep.unstratified_mde_pct)
    from mlsynth.utils.pangeo_helpers.pipeline import _mean_program_mde
    plain = _fit(_panel(n=26), compute_power=True)
    assert rep.unstratified_mde_pct == pytest.approx(_mean_program_mde(plain), rel=1e-9)
    assert rep.stratified_mde_pct == pytest.approx(_mean_program_mde(res), rel=1e-9)


def test_automatic_q_prices_the_q_it_selected():
    df = _panel()
    res = _fit(df, strata="region", compare_unstratified=True, max_supergeo_size=None)
    q = res.metadata["q_selected"]
    assert res.strata_price["A"].q == q
    plain = _fit(df, max_supergeo_size=q, compute_power=True, refit_design=False)
    assert res.strata_price["A"].unstratified_cost == pytest.approx(_costs(plain, "A", 21, 30)[0], rel=1e-9), \
        "the unstratified design was not made at the stratified design's Q"


@pytest.mark.parametrize("q", [None, 1, 2])
def test_the_comparison_design_is_made_at_the_q_the_stratified_design_used(monkeypatch, q):
    """Unit, over automatic Q and every Q this panel admits: the design across all markets is run once, at the Q the
    stratified design used, with no sweep of its own. On this panel the unstratified sweep would choose the same Q,
    so the costs alone (test_automatic_q_prices_the_q_it_selected) cannot tell a comparison made at the selected Q
    from one that ran a sweep of its own; the calls can."""
    from mlsynth.utils.pangeo_helpers import pipeline
    seen, real = [], pipeline.run_pangeo

    def spy(*args, **kwargs):
        inputs = args[0] if args else kwargs["inputs"]
        seen.append((bool(inputs.cells), kwargs.get("max_supergeo_size", "absent"),
                     kwargs.get("compute_q_sweep", "absent")))
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline, "run_pangeo", spy)
    res = _fit(_panel(), strata="region", compare_unstratified=True, max_supergeo_size=q)
    used = res.max_supergeo_size
    assert q is None or used == q
    assert res.strata_price["A"].q == used
    assert [c for c in seen if not c[0]] == [(False, used, False)], seen


def test_run_pangeo_refuses_the_comparison_without_strata():
    from mlsynth.utils.pangeo_helpers import prepare_pangeo_inputs, run_pangeo
    inp = prepare_pangeo_inputs(_panel(), "sales", "arm", "unit", "time")
    with pytest.raises(MlsynthConfigError, match="needs strata"):
        run_pangeo(inp, max_supergeo_size=2, compute_power=False, compare_unstratified=True)


def test_the_unstratified_search_gap_is_reported():
    rep = _fit(_panel(), strata="region", compare_unstratified=True).strata_price["A"]
    assert rep.unstratified_gap is not None and rep.unstratified_gap >= 0


def test_by_default_nothing_is_priced():
    assert _fit(_panel(), strata="region").strata_price == {}


def test_compare_unstratified_needs_strata():
    with pytest.raises(MlsynthConfigError, match="name the strata column"):
        _fit(_panel(), compare_unstratified=True)       # refused by the config, before any design is made
