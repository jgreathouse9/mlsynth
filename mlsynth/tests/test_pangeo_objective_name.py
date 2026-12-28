"""The default objective is called ``"trajectory"``, and ``"ss_res"``, its earlier name, asks for the same design.

``ss_res`` names the arithmetic (a residual sum of squares, which ``r2`` and ``weighted`` are built on too).
``trajectory`` names what is matched: the two halves' weekly paths, where ``supergeo_total`` matches their totals. The
config stores the one public name, the result reports it, and the search keeps ``ss_res`` as its own label.
"""
from __future__ import annotations

import json
import warnings
from typing import get_args

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from mlsynth import PANGEO
from mlsynth.config_models import PANGEOConfig
from mlsynth.exceptions import MlsynthConfigError
from mlsynth.spec import load_spec
from mlsynth.utils.pangeo_helpers import make_seasonal_sales_panel, pipeline, triplet_design
from mlsynth.utils.pangeo_helpers.parallelism import cost_name, option_name
from mlsynth.utils.pangeo_helpers.setup import prepare_pangeo_inputs

NAMES = ("trajectory", "r2", "weighted", "supergeo_total")


def _panel(n=8, seed=1, T=30, post=0):
    d = make_seasonal_sales_panel(units_per_arm=n, arms=("A",), T=T + post, seed=seed)
    d["post"] = (d["time"].rank(method="dense") > T).astype(int)
    alone, *others = sorted(d["unit"].unique())
    d["cell"] = np.select([d["unit"] == alone, d["unit"].isin(others[:4])], ["one market", "four"], "the rest")
    return d


def _config(d, **kw):
    return {"df": d, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "display_graphs": False, **kw}


def _fit(d, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PANGEO(_config(d, **kw)).fit()


def _design(res):
    """Every number of the design, and what the result says it minimized."""
    pairs = [(p.treatment, p.control, p.gap_variance, p.parallelism_r2)
             for arm in sorted(res.arm_designs) for p in res.arm_designs[arm].pairs]
    return pairs, res.metadata["objective"], None if res.power is None else repr(vars(res.power))


# smoke ----------------------------------------------------------------------------------------------------------------
def test_a_default_fit_reports_the_trajectory_objective():
    res = _fit(_panel(), max_supergeo_size=2)
    assert res.metadata["objective"] == "trajectory"
    assert all(np.isfinite(p.gap_variance) for p in res.arm_designs["A"].pairs)


# unit -----------------------------------------------------------------------------------------------------------------
def test_the_config_defaults_to_trajectory_and_stores_one_name():
    d = _panel()
    assert PANGEOConfig(**_config(d)).objective == "trajectory"
    assert PANGEOConfig(**_config(d, objective="ss_res")).objective == "trajectory"
    assert [PANGEOConfig(**_config(d, objective=o)).objective for o in NAMES] == list(NAMES)
    assert PANGEO(_config(d, objective="ss_res")).objective == "trajectory"


def test_the_default_is_the_least_sum_of_squared_centred_gaps():
    """What the name promises, by brute force: of the 15 pairings of six markets, the one whose weekly gaps, each less
    its own mean, have the least sum of squares. The totals pick another pairing on this panel."""
    d = _panel(n=6, seed=3)
    Y = d.pivot(index="time", columns="unit", values="sales")

    def pairings(left):
        if not left:
            yield ()
        for j in range(1, len(left)):
            for rest in pairings(left[1:j] + left[j + 1:]):
                yield ((left[0], left[j]),) + rest

    def path(a, b):
        gap = (Y[a] - Y[b]).to_numpy()
        return float(((gap - gap.mean()) ** 2).sum())

    def total(a, b):
        return float((Y[a].sum() - Y[b].sum()) ** 2)

    best = {f: min(pairings(tuple(Y.columns)), key=lambda m: sum(f(a, b) for a, b in m)) for f in (path, total)}
    got = {o: {frozenset(p.treatment + p.control) for p in
               _fit(d, max_supergeo_size=1, objective=o).arm_designs["A"].pairs} for o in ("trajectory", "supergeo_total")}
    assert got["trajectory"] == {frozenset(m) for m in best[path]}
    assert got["supergeo_total"] == {frozenset(m) for m in best[total]}
    assert got["trajectory"] != got["supergeo_total"]


@pytest.mark.parametrize("options", [
    dict(max_supergeo_size=1), dict(max_supergeo_size=2), dict(max_supergeo_size=2, refit_design=False),
    dict(post_col="post", max_supergeo_size=2), dict(), dict(strata=["cell"], small_strata="merge", max_supergeo_size=2),
    dict(supergeos_per_group=3, max_supergeo_size=1)],
    ids=["pairs", "groups", "one solve", "after the test", "automatic size", "merged strata", "groups of three"])
def test_both_names_give_the_same_design(options):
    d = _panel(n=9 if "supergeos_per_group" in options else 10, post=6 if "post_col" in options else 0)
    new, old = (_fit(d, objective=o, **options) for o in ("trajectory", "ss_res"))
    assert _design(new) == _design(old) and new.metadata["objective"] == "trajectory"
    assert new.merged_strata == old.merged_strata and bool(new.merged_strata) == ("strata" in options)


@pytest.mark.parametrize("name", ["trajectory", "ss_res"])
def test_the_solvers_take_either_name_and_report_the_public_one(name):
    d = _panel(n=9)
    inputs = prepare_pangeo_inputs(d, outcome="sales", arm="arm", unitid="unit", time="time")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for solve in (pipeline.run_pangeo, triplet_design.run_triplets):
            assert solve(inputs, max_supergeo_size=1, objective=name).metadata["objective"] == "trajectory"


def test_the_option_lists_the_new_name_first_and_the_old_one_last():
    field = PANGEOConfig.model_fields["objective"]
    assert field.default == "trajectory" and get_args(field.annotation) == (*NAMES, "ss_res")


def test_a_specification_saved_under_the_old_name_still_loads(tmp_path):
    d, path = _panel(), tmp_path / "design.json"
    path.write_text(json.dumps({"estimator": "PANGEO", "objective": "ss_res", **{
        k: v for k, v in _config(d).items() if k != "df"}}))
    assert load_spec(path, df=d).objective == "trajectory"


# failure --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["trajectories", "Trajectory", "SS_RES", "", None, 3, ["trajectory"], {"a": 1}])
def test_another_name_is_refused(bad):
    with pytest.raises(MlsynthConfigError, match="objective"):
        PANGEO(_config(_panel(), objective=bad))


def test_groups_of_three_name_the_objectives_they_take():
    with pytest.raises(MlsynthConfigError, match="'trajectory' and 'weighted'"):
        PANGEO(_config(_panel(n=9), objective="r2", supergeos_per_group=3, max_supergeo_size=1))


# properties -----------------------------------------------------------------------------------------------------------
@settings(max_examples=200, deadline=None)
@given(st.one_of(st.sampled_from([*NAMES, "ss_res"]), st.text(max_size=12)))
def test_property_the_two_translations_undo_each_other(name):
    """Whatever the text: the search is never given ``trajectory`` and a result never says ``ss_res``; doing either
    twice changes nothing; and any other name comes through as it was, for the check that refuses it."""
    assert cost_name(name) != "trajectory" and option_name(name) != "ss_res"
    assert cost_name(cost_name(name)) == cost_name(name) and option_name(option_name(name)) == option_name(name)
    assert cost_name(option_name(name)) == cost_name(name) and option_name(cost_name(name)) == option_name(name)
    if name not in ("trajectory", "ss_res"):
        assert cost_name(name) == option_name(name) == name


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), n=st.integers(4, 9), T=st.integers(8, 40), q=st.sampled_from([1, 2]),
       refit=st.booleans(), coin=st.integers(0, 2 ** 31))
def test_property_the_old_name_asks_for_the_same_design_on_any_panel(seed, n, T, q, refit, coin):
    d = _panel(n=n, seed=seed, T=T)
    new, old = (_design(_fit(d, objective=o, max_supergeo_size=q, refit_design=refit, assignment_seed=coin))
                for o in ("trajectory", "ss_res"))
    assert new == old
