"""PANGEO weights each supergeo pair by a quantity fixed before its coin.

Each pair's coin decides which half is treated. The pair's weight in the program and arm effects, in the
matched-pair standard error and in the power analysis is the total ``weight_col`` value of all its markets (its
market count without ``weight_col``), so it is the same whichever half the coin treats. Before, it was the treated
half's total, which made the weights, and the estimand, depend on the coins (PANGEO_ROADMAP.md, phase 5f, item 1).
"""
from __future__ import annotations

import dataclasses
import functools

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.utils.pangeo_helpers import effects, make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.power import compute_pangeo_power


@functools.lru_cache(maxsize=None)
def _fit(weighted: bool = True, Q: int = 2, refit: bool = True):
    df = make_seasonal_sales_panel(units_per_arm=9, arms=("A",), T=60, seed=0)
    units = sorted(df["unit"].unique())
    w = dict(zip(units, np.random.default_rng(3).lognormal(0.0, 1.5, len(units))))   # spread over ~2 decades
    df = df.assign(w=df["unit"].map(w))
    cfg = dict(df=df, outcome="sales", arm="arm", unitid="unit", time="time", max_supergeo_size=Q,
               display_graphs=False, compute_power=False, refit_design=refit)
    if weighted:
        cfg["weight_col"] = "w"
    return PANGEO(cfg).fit(), df


def _flip(p):
    """The same pair with the other half treated."""
    return dataclasses.replace(p, treatment=list(p.control), control=list(p.treatment),
                               treatment_mean=p.control_mean, control_mean=p.treatment_mean)


def _design(res, flips):
    d = res.arm_designs["A"]
    pairs = [_flip(p) if f else p for p, f in zip(d.pairs, flips)]
    return dataclasses.replace(d, pairs=pairs)


def _inputs(df, weighted=True):
    from mlsynth.utils.pangeo_helpers import prepare_pangeo_inputs
    kw = dict(weight_col="w") if weighted else {}
    return prepare_pangeo_inputs(df, "sales", "arm", "unit", "time", **kw)


def _records(res, df, flips, weighted=True):
    inp = _inputs(df, weighted)
    pos = {u: i for i, u in enumerate(inp.unit_names)}
    Y_post = inp.Y[:, -6:]
    return effects._pair_records(_design(res, flips), pos, Y_post, inp.weights), inp, pos


# --- unit -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("weighted", [True, False])
def test_a_pairs_weight_is_its_markets_total(weighted):
    res, df = _fit(weighted)
    recs, inp, pos = _records(res, df, [False] * 99, weighted)
    for r, p in zip(recs, res.arm_designs["A"].pairs):
        members = [pos[u] for u in p.treatment + p.control]
        expect = float(inp.weights[members].sum()) if weighted else float(len(members))
        assert r["weight"] == pytest.approx(expect, rel=1e-12)


def test_the_fixture_has_pairs_with_unequal_halves():
    """Treated-half and whole-pair weights differ here, so the tests can tell them apart."""
    res, df = _fit()
    inp = _inputs(df)
    pos = {u: i for i, u in enumerate(inp.unit_names)}
    shares = [inp.weights[[pos[u] for u in p.treatment]].sum() / inp.weights[[pos[u] for u in p.treatment + p.control]].sum()
              for p in res.arm_designs["A"].pairs]
    assert np.ptp(shares) > 0.05


# --- property: the coins do not move the weights ---------------------------------------------------------------------

@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(flips=st.lists(st.booleans(), min_size=5, max_size=5), weighted=st.booleans())
def test_the_weights_do_not_depend_on_the_coins(flips, weighted):
    res, df = _fit(weighted)
    a, _, _ = _records(res, df, [False] * 5, weighted)
    b, _, _ = _records(res, df, flips, weighted)
    assert [r["weight"] for r in a] == pytest.approx([r["weight"] for r in b], rel=1e-12)


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(flips=st.lists(st.booleans(), min_size=5, max_size=5))
def test_the_power_does_not_depend_on_the_coins(flips):
    res, df = _fit()
    pop = df.groupby("unit")["w"].mean().to_dict()
    a = compute_pangeo_power({"A": _design(res, [False] * 5)}, unit_weights=pop)
    b = compute_pangeo_power({"A": _design(res, flips)}, unit_weights=pop)
    for pa, pb in zip(a.program.points, b.program.points):
        assert pb.se == pytest.approx(pa.se, rel=1e-9)


def test_the_power_and_the_effects_weight_alike():
    res, df = _fit(refit=False)               # the weights of one design, which the effects read and power judges
    recs, inp, pos = _records(res, df, [False] * 99)
    pop = df.groupby("unit")["w"].mean().to_dict()
    pw = compute_pangeo_power(res.arm_designs, unit_weights=pop)
    w = np.array([r["weight"] for r in recs])
    w = w / w.sum()
    from mlsynth.utils.pangeo_helpers.power import _variance_inflation
    rho = pw.serial_correlation
    for pt in pw.program.points:
        var = 0.0
        for wp, p in zip(w, res.arm_designs["A"].pairs):
            r = np.asarray(p.holdout_resid, dtype=float)
            T0 = int(np.asarray(p.treatment_mean).size)
            var += wp ** 2 * float(r @ r) / max(r.size - 1, 1) * (_variance_inflation(pt.post_periods, rho)
                                                                    + _variance_inflation(T0, rho))
        assert pt.se == pytest.approx(np.sqrt(var), rel=1e-9)


# --- edge -----------------------------------------------------------------------------------------------------------

def test_pairs_of_single_markets_weight_by_both_markets():
    res, df = _fit(True, Q=1)
    recs, inp, pos = _records(res, df, [False] * 99)
    for r, p in zip(recs, res.arm_designs["A"].pairs):
        assert len(p.treatment) == len(p.control) == 1
        assert r["weight"] == pytest.approx(float(inp.weights[[pos[p.treatment[0]], pos[p.control[0]]]].sum()))


# --- smoke: end to end ----------------------------------------------------------------------------------------------

def test_a_fit_with_effects_reports_finite_estimates():
    res, df = _fit()
    inp = _inputs(df)
    eff = effects.compute_pangeo_effects(res, inp, inp.Y[:, -6:])
    assert np.isfinite(eff.program.att) and np.isfinite(eff.randomization["program"].att)
    assert np.isfinite(eff.randomization["program"].se_pair)


def test_the_design_only_plot_weights_pairs_by_their_market_count(monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mlsynth.utils.pangeo_helpers.plotter import plot_pangeo
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    res, _ = _fit(False)
    res = res.model_copy(update={"effects": None})
    plt.close("all")
    plot_pangeo(res, save=False)
    line = plt.gcf().axes[0].lines[0].get_ydata()
    pairs = res.arm_designs["A"].pairs
    w = np.array([len(p.treatment) + len(p.control) for p in pairs], dtype=float)
    expect = (w / w.sum()) @ np.vstack([p.treatment_mean for p in pairs])
    by_treated = np.array([len(p.treatment) for p in pairs], dtype=float)
    assert np.allclose(line, expect, rtol=1e-12)
    assert not np.allclose(expect, (by_treated / by_treated.sum()) @ np.vstack([p.treatment_mean for p in pairs]))
    plt.close("all")
