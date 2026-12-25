"""The two-step covariate adjustment as a shared helper.

The adjustment fits ``outcome ~ covariates | unit + time`` on the rows with no
treatment, keeps the covariate slopes, and subtracts ``X @ beta`` from the
outcome on every row. SDID gained it first; it lives in
``mlsynth.utils.covariate_adjustment`` so that any estimator can call it, and
SDID's own module re-exports the same objects.

The panels here are built in the file, with the truth planted, so that the
module is tested without the SDID reference data. The cross-validation against
``xsynthdid`` stays in ``test_sdid_covariates.py``.
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

pd = pytest.importorskip("pandas")

from mlsynth.exceptions import MlsynthDataError, MlsynthEstimationError

MODULE = "mlsynth.utils.covariate_adjustment"
MOVED = ("_design_matrix", "_absorb", "twfe_covariate_beta", "adjust_outcome_for_covariates")


def _panel(seed=0, n=8, T=12, n_treated=2, n_post=4, beta=(1.5,), noise=0.0, effect=3.0):
    """A long panel ``y = a_i + g_t + x @ beta + effect * treat + noise``.

    The covariates vary by unit and period on top of a unit part and a period
    part, so the fixed effects absorb some of each and not all of it.
    """
    rng = np.random.default_rng(seed)
    u, t = np.repeat(np.arange(n), T), np.tile(np.arange(T), n)
    a, g = 5.0 * rng.normal(size=n), 3.0 * rng.normal(size=T)
    frame = pd.DataFrame({"u": u, "t": t})
    fitted = np.zeros(n * T)
    for j, b in enumerate(beta):
        x = 20.0 + 2.0 * rng.normal(size=n)[u] + rng.normal(size=T)[t] + rng.normal(size=n * T)
        frame[f"x{j}"] = x
        fitted += b * x
    frame["treat"] = ((u < n_treated) & (t >= T - n_post)).astype(int)
    frame["fe"] = a[u] + g[t]
    frame["y"] = frame["fe"] + fitted + effect * frame["treat"] + noise * rng.normal(size=n * T)
    return frame


def _kw(frame, k=1):
    return dict(unit="u", time="t", outcome="y", treat="treat", covariates=[f"x{j}" for j in range(k)])


# --------------------------------------------------------------------------- where the helper lives
class TestWhereItLives:
    @pytest.mark.parametrize("name", MOVED)
    def test_the_shared_module_defines_it(self, name):
        import mlsynth.utils.covariate_adjustment as shared
        assert getattr(shared, name).__module__ == MODULE

    @pytest.mark.parametrize("name", MOVED)
    def test_sdid_re_exports_the_same_object(self, name):
        import mlsynth.utils.covariate_adjustment as shared
        import mlsynth.utils.sdid_helpers.covariates as sdid
        assert getattr(sdid, name) is getattr(shared, name)

    def test_sdid_runs_the_shared_function(self):
        import mlsynth.utils.covariate_adjustment as shared
        import mlsynth.utils.sdid_helpers.orchestration as orchestration
        assert orchestration.adjust_outcome_for_covariates is shared.adjust_outcome_for_covariates

    def test_the_shared_module_does_not_import_sdid(self):
        """The dependency runs one way: an estimator's package imports the shared helper."""
        import ast
        import mlsynth.utils.covariate_adjustment as shared
        tree = ast.parse(open(shared.__file__).read())
        imported = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        imported += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
        assert imported, "the module imports nothing, so the check would pass on any source"
        assert not [name for name in imported if "_helpers" in name or "estimators" in name]


# --------------------------------------------------------------------------- smoke
def test_smoke():
    from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
    frame = _panel(noise=0.5)
    out = adjust_outcome_for_covariates(frame, **_kw(frame))
    assert isinstance(out, np.ndarray)
    assert out.shape == (len(frame),)
    assert np.all(np.isfinite(out))


# --------------------------------------------------------------------------- the planted truth
class TestThePlantedTruth:
    @pytest.mark.parametrize("beta", [(1.5,), (-0.7, 2.0), (0.3, -1.1, 4.0)])
    def test_the_slopes_are_recovered_without_noise(self, beta):
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _panel(beta=beta)
        cols = [f"x{j}" for j in range(len(beta))]
        got = twfe_covariate_beta(frame[frame.treat == 0], "y", cols, "u", "t")
        np.testing.assert_allclose(got, beta, rtol=0, atol=1e-9)

    def test_the_adjusted_outcome_is_the_outcome_less_the_covariate_part(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel(beta=(1.5, -0.7))
        got = adjust_outcome_for_covariates(frame, **_kw(frame, 2))
        want = frame["fe"] + 3.0 * frame["treat"]
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-8)

    def test_the_treated_rows_are_adjusted_too(self):
        """Fit on the untreated rows, subtract on every row."""
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel()
        got = adjust_outcome_for_covariates(frame, **_kw(frame))
        treated = frame["treat"].to_numpy() == 1
        assert treated.any()
        moved = np.abs(got - frame["y"].to_numpy())
        assert moved[treated].min() > 1.0

    def test_the_fixed_effects_stay_in_the_outcome(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel()
        got = adjust_outcome_for_covariates(frame, **_kw(frame))
        untreated = frame["treat"].to_numpy() == 0
        np.testing.assert_allclose(got[untreated], frame["fe"].to_numpy()[untreated], rtol=0, atol=1e-8)
        assert np.ptp(frame["fe"].to_numpy()) > 5.0

    def test_the_treated_rows_never_enter_the_fit(self):
        """An effect of any size on the treated rows leaves the slopes where they were."""
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        a, b = _panel(effect=0.0, noise=0.3), _panel(effect=1e6, noise=0.3)
        ya, yb = (adjust_outcome_for_covariates(f, **_kw(f)) for f in (a, b))
        untreated = a["treat"].to_numpy() == 0
        np.testing.assert_array_equal(ya[untreated], yb[untreated])

    def test_add_mean_shifts_every_row_by_one_constant(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel(noise=0.2)
        plain = adjust_outcome_for_covariates(frame, **_kw(frame))
        kept = adjust_outcome_for_covariates(frame, add_mean=True, **_kw(frame))
        shift = kept - plain
        assert np.ptp(shift) < 1e-9
        np.testing.assert_allclose(kept.mean(), frame["y"].mean(), rtol=0, atol=1e-9)

    def test_a_categorical_covariate_becomes_dummies(self):
        from mlsynth.utils.covariate_adjustment import _design_matrix, twfe_covariate_beta
        frame = _panel(noise=0.0, beta=(0.0,))
        rng = np.random.default_rng(5)
        level = rng.choice(["dry", "rain", "snow"], size=len(frame))
        frame["sky"] = level
        frame["y"] = frame["fe"] + 2.0 * (level == "rain") - 4.0 * (level == "snow")
        X = _design_matrix(frame, ["sky"])
        assert X.shape == (len(frame), 2)
        got = twfe_covariate_beta(frame, "y", ["sky"], "u", "t")
        np.testing.assert_allclose(got, [2.0, -4.0], rtol=0, atol=1e-9)


# --------------------------------------------------------------------------- which rows fit the slopes
class TestTheEstimationRows:
    def test_the_default_is_every_untreated_row(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel(noise=0.4)
        mask = frame["treat"].to_numpy() == 0
        default = adjust_outcome_for_covariates(frame, **_kw(frame))
        np.testing.assert_array_equal(default, adjust_outcome_for_covariates(frame, rows=mask, **_kw(frame)))

    def test_a_column_name_selects_its_true_rows(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel(noise=0.4)
        frame["pre"] = frame["t"] < 8
        by_name = adjust_outcome_for_covariates(frame, rows="pre", **_kw(frame))
        by_mask = adjust_outcome_for_covariates(frame, rows=frame["pre"].to_numpy(), **_kw(frame))
        np.testing.assert_array_equal(by_name, by_mask)

    def test_other_rows_give_other_slopes(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel(noise=0.4)
        default = adjust_outcome_for_covariates(frame, **_kw(frame))
        pre = adjust_outcome_for_covariates(frame, rows=(frame["t"] < 8).to_numpy(), **_kw(frame))
        assert np.max(np.abs(default - pre)) > 1e-6


# --------------------------------------------------------------------------- the within transform
class TestTheWithinTransform:
    def _codes(self, n, T, keep=None):
        u, t = np.repeat(np.arange(n), T), np.tile(np.arange(T), n)
        keep = np.ones(n * T, bool) if keep is None else keep
        return u[keep], t[keep]

    def test_a_balanced_panel_gives_the_double_demeaned_values(self):
        from mlsynth.utils.covariate_adjustment import _absorb
        rng = np.random.default_rng(1)
        n, T = 6, 9
        x = rng.normal(size=(n, T))
        want = x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + x.mean()
        u, t = self._codes(n, T)
        np.testing.assert_allclose(_absorb(x.ravel(), u, t, n, T), want.ravel(), rtol=0, atol=1e-12)

    def test_an_unbalanced_panel_leaves_no_unit_or_period_mean(self):
        from mlsynth.utils.covariate_adjustment import _absorb
        rng = np.random.default_rng(2)
        n, T = 7, 10
        u_all, t_all = np.repeat(np.arange(n), T), np.tile(np.arange(T), n)
        keep = ~((u_all < 3) & (t_all >= 6))
        u, t = u_all[keep], t_all[keep]
        out = _absorb(rng.normal(size=keep.sum()), u, t, n, T)
        assert np.max(np.abs(np.bincount(u, weights=out, minlength=n))) < 1e-9
        assert np.max(np.abs(np.bincount(t, weights=out, minlength=T))) < 1e-9

    def test_one_pass_is_not_enough_off_a_balanced_panel(self):
        """The reason the transform iterates: a single pass leaves unit means behind."""
        from mlsynth.utils.covariate_adjustment import _absorb
        rng = np.random.default_rng(3)
        n, T = 7, 10
        u_all, t_all = np.repeat(np.arange(n), T), np.tile(np.arange(T), n)
        keep = ~((u_all < 3) & (t_all >= 6))
        u, t = u_all[keep], t_all[keep]
        x = rng.normal(size=keep.sum())
        once = x - (np.bincount(u, weights=x, minlength=n) / np.bincount(u, minlength=n))[u]
        once = once - (np.bincount(t, weights=once, minlength=T) / np.bincount(t, minlength=T))[t]
        assert np.max(np.abs(once - _absorb(x, u, t, n, T))) > 1e-3

    def test_a_matrix_is_transformed_column_by_column(self):
        from mlsynth.utils.covariate_adjustment import _absorb
        rng = np.random.default_rng(4)
        n, T = 5, 8
        u, t = self._codes(n, T)
        X = rng.normal(size=(n * T, 3))
        got = _absorb(X, u, t, n, T)
        for j in range(3):
            np.testing.assert_allclose(got[:, j], _absorb(X[:, j], u, t, n, T), rtol=0, atol=1e-13)

    def test_the_input_is_not_changed(self):
        from mlsynth.utils.covariate_adjustment import _absorb
        n, T = 4, 5
        u, t = self._codes(n, T)
        x = np.arange(n * T, dtype=float) ** 1.5
        before = x.copy()
        _absorb(x, u, t, n, T)
        np.testing.assert_array_equal(x, before)


# --------------------------------------------------------------------------- edge cases
class TestEdges:
    def test_a_single_treated_unit(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel(n_treated=1)
        got = adjust_outcome_for_covariates(frame, **_kw(frame))
        np.testing.assert_allclose(got, frame["fe"] + 3.0 * frame["treat"], rtol=0, atol=1e-8)

    def test_nothing_treated_fits_on_every_row(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel(n_treated=0)
        got = adjust_outcome_for_covariates(frame, **_kw(frame))
        np.testing.assert_allclose(got, frame["fe"], rtol=0, atol=1e-8)

    def test_two_units_and_two_periods_fit_one_slope(self):
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = pd.DataFrame({"u": [0, 0, 1, 1], "t": [0, 1, 0, 1], "x": [0.0, 1.0, 0.0, 3.0]})
        frame["y"] = 2.0 * frame["x"] + 5.0 * frame["u"] - 1.0 * frame["t"]
        np.testing.assert_allclose(twfe_covariate_beta(frame, "y", ["x"], "u", "t"), [2.0], rtol=0, atol=1e-12)

    def test_no_covariates_leave_the_outcome_as_it_is(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates, twfe_covariate_beta
        frame = _panel(noise=0.3)
        assert twfe_covariate_beta(frame, "y", [], "u", "t").shape == (0,)
        kw = _kw(frame)
        kw["covariates"] = []
        np.testing.assert_array_equal(adjust_outcome_for_covariates(frame, **kw), frame["y"].to_numpy())

    def test_units_and_periods_may_be_labelled_by_strings(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel()
        named = frame.assign(u=frame["u"].map(lambda i: f"geo{i:02d}"), t=frame["t"].map(lambda i: f"2024-{i + 1:02d}"))
        np.testing.assert_allclose(adjust_outcome_for_covariates(named, **_kw(named)),
                                   adjust_outcome_for_covariates(frame, **_kw(frame)), rtol=0, atol=1e-9)


# --------------------------------------------------------------------------- failures are reported
class TestFailures:
    @pytest.mark.parametrize("absent", ["u", "t", "y", "treat"])
    def test_a_missing_structural_column_is_named(self, absent):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel()
        with pytest.raises(MlsynthDataError, match=absent):
            adjust_outcome_for_covariates(frame.drop(columns=[absent]), **_kw(frame))

    def test_a_missing_covariate_is_named(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel()
        kw = _kw(frame)
        kw["covariates"] = ["x0", "ghost"]
        with pytest.raises(MlsynthDataError, match="ghost"):
            adjust_outcome_for_covariates(frame, **kw)

    def test_the_regression_names_a_missing_column(self):
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _panel()
        with pytest.raises(MlsynthDataError, match="ghost"):
            twfe_covariate_beta(frame, "y", ["ghost"], "u", "t")

    @pytest.mark.parametrize("column", ["x0", "y"])
    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_a_non_finite_value_on_a_fitting_row(self, column, bad):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel()
        frame.loc[frame.index[5], column] = bad
        assert frame.loc[frame.index[5], "treat"] == 0
        with pytest.raises(MlsynthDataError, match="NaN/inf"):
            adjust_outcome_for_covariates(frame, **_kw(frame))

    @pytest.mark.parametrize("column,counted", [("u", "2 row(s) have no unit and 0 no time"),
                                                ("t", "0 row(s) have no unit and 2 no time")])
    def test_a_row_with_no_unit_or_no_time_label(self, column, counted):
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _panel().astype({"u": float, "t": float})
        frame.loc[frame.index[[3, 40]], column] = np.nan
        with pytest.raises(MlsynthDataError, match="label on every row") as caught:
            twfe_covariate_beta(frame, "y", ["x0"], "u", "t")
        assert counted in str(caught.value)

    def test_every_row_treated(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel().assign(treat=1)
        with pytest.raises(MlsynthEstimationError, match="untreated rows"):
            adjust_outcome_for_covariates(frame, **_kw(frame))

    def test_no_rows_to_fit(self):
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        with pytest.raises(MlsynthEstimationError, match="no rows"):
            twfe_covariate_beta(_panel().iloc[:0], "y", ["x0"], "u", "t")

    def test_no_more_rows_than_covariates(self):
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _panel(beta=(1.0, 1.0))
        with pytest.raises(MlsynthEstimationError, match="not enough"):
            twfe_covariate_beta(frame.iloc[:2], "y", ["x0", "x1"], "u", "t")

    def test_rows_the_effects_fit_exactly_leave_nothing_to_fit_a_slope_on(self):
        """Three units and four periods, two units keeping one period: six rows, and effects of rank six."""
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _block_panel(0, n=3, T=4, n_treated=2, n_post=3)
        assert len(frame) == 6
        with pytest.raises(MlsynthEstimationError, match="0 degree") as caught:
            twfe_covariate_beta(frame, "y", ["x0"], "u", "t")
        assert "not enough" in str(caught.value) and "explained entirely" not in str(caught.value)

    @pytest.mark.parametrize("k,enough", [(1, True), (2, True), (3, False)])
    def test_as_many_degrees_of_freedom_as_covariates_is_enough(self, k, enough):
        """Three units by two periods leave two degrees of freedom."""
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        rng = np.random.default_rng(8)
        frame = pd.DataFrame({"u": np.repeat(np.arange(3), 2), "t": np.tile(np.arange(2), 3)})
        for j in range(3):
            frame[f"x{j}"] = rng.normal(size=6)
        frame["y"] = 2.0 * frame["x0"] + frame["u"]
        cols = [f"x{j}" for j in range(k)]
        if enough:
            assert twfe_covariate_beta(frame, "y", cols, "u", "t").shape == (k,)
        else:
            with pytest.raises(MlsynthEstimationError, match="2 degree"):
                twfe_covariate_beta(frame, "y", cols, "u", "t")

    def test_two_panels_that_share_nothing_keep_a_degree_of_freedom_each(self):
        """The effects' rank is units plus periods less the number of separate panels, here 4 + 4 - 2."""
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        rng = np.random.default_rng(9)
        one = pd.DataFrame({"u": np.repeat(np.arange(2), 2), "t": np.tile(np.arange(2), 2)})
        frame = pd.concat([one, one + 2], ignore_index=True)
        frame["x0"], frame["x1"], frame["x2"] = rng.normal(size=(3, 8))
        frame["y"] = 2.0 * frame["x0"] - frame["x1"] + frame["u"]
        np.testing.assert_allclose(twfe_covariate_beta(frame, "y", ["x0", "x1"], "u", "t"), [2.0, -1.0], atol=1e-9)
        with pytest.raises(MlsynthEstimationError, match="2 degree"):
            twfe_covariate_beta(frame, "y", ["x0", "x1", "x2"], "u", "t")

    def test_a_category_seen_only_on_rows_outside_the_fit(self):
        """Its indicator has no slope: the fit never saw it, and the adjustment needs one for every column."""
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel(noise=0.3)
        other = np.random.default_rng(21).choice(["none", "flyer"], size=len(frame))
        frame["promo"] = np.where(frame["treat"] == 1, "launch", other)
        kw = _kw(frame)
        kw["covariates"] = ["x0", "promo"]
        with pytest.raises(MlsynthEstimationError, match="categorical level"):
            adjust_outcome_for_covariates(frame, **kw)

    def test_a_mask_of_the_wrong_length(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel()
        with pytest.raises(MlsynthDataError, match="rows mask has shape"):
            adjust_outcome_for_covariates(frame, rows=np.ones(3, bool), **_kw(frame))

    def test_an_unknown_rows_column(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel()
        with pytest.raises(MlsynthDataError, match="nowhere"):
            adjust_outcome_for_covariates(frame, rows="nowhere", **_kw(frame))


# --------------------------------------------------------------------------- properties
_seeds = st.integers(0, 10_000)


@settings(max_examples=40, deadline=None)
@given(seed=_seeds, n=st.integers(3, 9), T=st.integers(4, 12), by=st.sampled_from(["u", "t", "both"]),
       size=st.floats(-50.0, 50.0))
def test_a_unit_or_period_constant_added_to_a_covariate_changes_no_slope(seed, n, T, by, size):
    """The fixed effects absorb a constant by unit and a constant by period, so the slopes cannot see either."""
    from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
    frame = _panel(seed=seed, n=n, T=T, n_treated=1, n_post=2, noise=0.5)
    rng = np.random.default_rng(seed + 1)
    shift = np.zeros(len(frame))
    if by in ("u", "both"):
        shift += size * rng.normal(size=n)[frame["u"].to_numpy()]
    if by in ("t", "both"):
        shift += size * rng.normal(size=T)[frame["t"].to_numpy()]
    fit = frame[frame.treat == 0]
    base = twfe_covariate_beta(fit, "y", ["x0"], "u", "t")
    moved = twfe_covariate_beta(fit.assign(x0=(frame["x0"] + shift)[frame.treat == 0]), "y", ["x0"], "u", "t")
    np.testing.assert_allclose(moved, base, rtol=1e-7, atol=1e-7)


@settings(max_examples=40, deadline=None)
@given(seed=_seeds, n=st.integers(3, 9), T=st.integers(4, 12), scale=st.sampled_from([1e-4, 0.5, 3.0, 1e4]))
def test_rescaling_a_covariate_leaves_the_adjusted_outcome(seed, n, T, scale):
    from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
    frame = _panel(seed=seed, n=n, T=T, n_treated=1, n_post=2, noise=0.5)
    base = adjust_outcome_for_covariates(frame, **_kw(frame))
    scaled = adjust_outcome_for_covariates(frame.assign(x0=scale * frame["x0"]), **_kw(frame))
    np.testing.assert_allclose(scaled, base, rtol=1e-8, atol=1e-7)


@settings(max_examples=30, deadline=None)
@given(seed=_seeds, n=st.integers(3, 9), T=st.integers(4, 12))
def test_shuffling_the_rows_shuffles_the_adjusted_outcome(seed, n, T):
    from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
    frame = _panel(seed=seed, n=n, T=T, n_treated=1, n_post=2, noise=0.5)
    order = np.random.default_rng(seed + 2).permutation(len(frame))
    base = adjust_outcome_for_covariates(frame, **_kw(frame))
    shuffled = adjust_outcome_for_covariates(frame.iloc[order].reset_index(drop=True), **_kw(frame))
    np.testing.assert_allclose(shuffled, base[order], rtol=1e-9, atol=1e-8)


@settings(max_examples=30, deadline=None)
@given(seed=_seeds, n=st.integers(3, 9), T=st.integers(4, 12), n_treated=st.integers(0, 2), n_post=st.integers(1, 3))
def test_the_within_transform_is_a_projection(seed, n, T, n_treated, n_post):
    """Applied twice it changes nothing, and what it returns has no unit mean and no period mean."""
    from mlsynth.utils.covariate_adjustment import _absorb
    u_all, t_all = np.repeat(np.arange(n), T), np.tile(np.arange(T), n)
    keep = ~((u_all < n_treated) & (t_all >= T - n_post))
    u, t = u_all[keep], t_all[keep]
    x = np.random.default_rng(seed).normal(size=keep.sum())
    once = _absorb(x, u, t, n, T)
    np.testing.assert_allclose(_absorb(once, u, t, n, T), once, rtol=0, atol=1e-9)
    assert np.max(np.abs(np.bincount(u, weights=once, minlength=n))) < 1e-8
    assert np.max(np.abs(np.bincount(t, weights=once, minlength=T))) < 1e-8


# --------------------------------------------------------------------------- a covariate with no slope to fit
def _block_panel(seed=0, n=12, T=20, n_treated=3, n_post=5):
    """Untreated rows of a panel whose treated units lose their last periods."""
    rng = np.random.default_rng(seed)
    u, t = np.repeat(np.arange(n), T), np.tile(np.arange(T), n)
    keep = ~((u < n_treated) & (t >= T - n_post))
    u, t = u[keep], t[keep]
    a, g = rng.normal(size=n), rng.normal(size=T)
    frame = pd.DataFrame({"u": u, "t": t})
    frame["x0"] = 20.0 + 2.0 * a[u] + g[t] + rng.normal(size=len(u))
    frame["y"] = 4.0 * a[u] - 2.0 * g[t] + 1.5 * frame["x0"] + 0.3 * rng.normal(size=len(u))
    frame.attrs["a"], frame.attrs["g"] = a, g
    return frame


def _fe_part(frame, by, level=20.0, size=1.0):
    a, g = frame.attrs["a"], frame.attrs["g"]
    u, t = frame["u"].to_numpy(), frame["t"].to_numpy()
    part = {"unit": 7.0 * a[u], "period": 4.0 * g[t], "both": 7.0 * a[u] + 4.0 * g[t],
            "constant": np.zeros(len(u))}[by]
    return level + size * part


#: Levels and sizes of an absorbed covariate. The stored values round at one part in 4.5e15 of the
#: level, and that rounding is variation the effects do not explain, so the pairs keep the level
#: within about 1e6 times the size.
_UNITS = [(0.0, 1e-6), (0.0, 1.0), (0.0, 1e6), (20.0, 1e-6), (20.0, 1.0), (1e6, 1.0), (1e6, 1e6),
          (1e9, 1e3), (1e9, 1e6)]


class TestACovariateWithNoSlopeToFit:
    """A covariate the unit and period effects explain entirely has no slope.

    Least squares on its within-transformed column, which is rounding error,
    returned a finite number of any size: 3.0e11, 6.9e11, -8.6e10 and -2.3e11 on
    four seeds of the 12-unit, 20-period panel below.
    """

    @pytest.mark.parametrize("by", ["unit", "period", "both", "constant"])
    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_it_raises_and_names_the_covariate(self, by, seed):
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _block_panel(seed)
        frame["weather"] = _fe_part(frame, by)
        with pytest.raises(MlsynthEstimationError, match="weather") as caught:
            twfe_covariate_beta(frame, "y", ["weather"], "u", "t")
        assert "unit and time effects" in str(caught.value)
        assert "collinear" not in str(caught.value)

    @pytest.mark.parametrize("value", [0.1, 7.0, 1e9 + 0.3])
    def test_a_constant_but_for_the_last_digit_of_one_entry_is_a_constant(self, value):
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _block_panel()
        frame["flat"] = value
        frame.loc[frame.index[17], "flat"] = np.nextafter(value, np.inf)
        assert frame["flat"].nunique() == 2
        with pytest.raises(MlsynthEstimationError, match="flat"):
            twfe_covariate_beta(frame, "y", ["flat"], "u", "t")

    def test_only_the_absorbed_covariate_is_named(self):
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _block_panel()
        frame["latitude"] = _fe_part(frame, "unit")
        with pytest.raises(MlsynthEstimationError) as caught:
            twfe_covariate_beta(frame, "y", ["x0", "latitude"], "u", "t")
        assert "'latitude'" in str(caught.value)
        assert "'x0'" not in str(caught.value)

    def test_the_real_covariate_is_fitted_once_the_absorbed_one_is_dropped(self):
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _block_panel()
        got = twfe_covariate_beta(frame, "y", ["x0"], "u", "t")
        assert abs(got[0] - 1.5) < 0.1

    @pytest.mark.parametrize("level,size", _UNITS)
    def test_the_rule_has_no_units(self, level, size):
        """The same covariate in other units, or measured from another origin, is as absorbed."""
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _block_panel()
        frame["weather"] = _fe_part(frame, "both", level=level, size=size)
        with pytest.raises(MlsynthEstimationError, match="weather"):
            twfe_covariate_beta(frame, "y", ["weather"], "u", "t")

    @pytest.mark.parametrize("size", [1e-9, 1e-3, 1.0, 1e6])
    def test_a_small_covariate_with_its_own_variation_is_fitted(self, size):
        """Small in its units is not absorbed: the slope scales, the fitted part does not."""
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _block_panel()
        base = twfe_covariate_beta(frame, "y", ["x0"], "u", "t")
        scaled = twfe_covariate_beta(frame.assign(x0=size * frame["x0"]), "y", ["x0"], "u", "t")
        np.testing.assert_allclose(scaled * size, base, rtol=1e-7)

    @pytest.mark.parametrize("share", [1e-2, 1e-4, 1e-6])
    def test_a_covariate_the_effects_nearly_explain_is_still_fitted(self, share):
        """Variation of its own a millionth the size of the explained part still gives the slope."""
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _block_panel()
        own = np.random.default_rng(11).normal(size=len(frame))
        frame["x"] = _fe_part(frame, "both") + share * own
        frame["y"] = frame.attrs["a"][frame["u"]] + 3.0 * own
        got = twfe_covariate_beta(frame, "y", ["x"], "u", "t")
        np.testing.assert_allclose(got, [3.0 / share], rtol=1e-6)

    def test_a_copy_of_an_earlier_covariate_is_named_as_collinear(self):
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _block_panel()
        frame["x1"] = 2.0 * frame["x0"] + _fe_part(frame, "both")
        with pytest.raises(MlsynthEstimationError) as caught:
            twfe_covariate_beta(frame, "y", ["x0", "x1"], "u", "t")
        assert "'x1'" in str(caught.value) and "'x0'" not in str(caught.value)
        assert "collinear" in str(caught.value) and "explained entirely" not in str(caught.value)

    def test_a_combination_of_two_earlier_covariates_is_named(self):
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _block_panel()
        frame["x1"] = np.random.default_rng(3).normal(size=len(frame))
        frame["x2"] = frame["x0"] - 3.0 * frame["x1"] + _fe_part(frame, "unit")
        with pytest.raises(MlsynthEstimationError, match="'x2'") as caught:
            twfe_covariate_beta(frame, "y", ["x0", "x1", "x2"], "u", "t")
        assert "collinear" in str(caught.value)

    def test_a_level_of_a_category_only_one_unit_has_is_named_by_its_column(self):
        from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
        frame = _block_panel()
        frame["region"] = np.where(frame["u"] < 6, "north", "south")
        with pytest.raises(MlsynthEstimationError, match="region_south"):
            twfe_covariate_beta(frame, "y", ["x0", "region"], "u", "t")

    def test_the_adjustment_reports_it_too(self):
        from mlsynth.utils.covariate_adjustment import adjust_outcome_for_covariates
        frame = _panel(noise=0.3)
        frame["altitude"] = 100.0 + 3.0 * frame["u"]
        kw = _kw(frame)
        kw["covariates"] = ["x0", "altitude"]
        with pytest.raises(MlsynthEstimationError, match="altitude"):
            adjust_outcome_for_covariates(frame, **kw)

    def test_a_full_rank_fit_is_the_least_squares_solution_of_the_within_columns(self):
        """The check reads the fit and does not change it."""
        from mlsynth.utils.covariate_adjustment import _absorb, _design_matrix, twfe_covariate_beta
        frame = _block_panel()
        frame["x1"] = np.random.default_rng(3).normal(size=len(frame))
        u, t = frame["u"].to_numpy(), frame["t"].to_numpy()
        Xw = _absorb(_design_matrix(frame, ["x0", "x1"]), u, t, 12, 20)
        yw = _absorb(frame["y"].to_numpy(), u, t, 12, 20)
        want = np.linalg.lstsq(Xw, yw, rcond=None)[0]
        np.testing.assert_array_equal(twfe_covariate_beta(frame, "y", ["x0", "x1"], "u", "t"), want)


class TestTheUnexplainedShare:
    """``_unexplained_share`` is the number the rule reads: sqrt(1 - R^2) of each column."""

    def _within(self, frame, cols):
        from mlsynth.utils.covariate_adjustment import _absorb, _design_matrix
        X = _design_matrix(frame, cols)
        return X, _absorb(X, frame["u"].to_numpy(), frame["t"].to_numpy(), 12, 20)

    def test_a_lone_covariate_keeps_its_within_share(self):
        from mlsynth.utils.covariate_adjustment import _unexplained_share
        frame = _block_panel()
        X, Xw = self._within(frame, ["x0"])
        got = _unexplained_share(X, Xw)
        centred = X[:, 0] - X[:, 0].mean()
        np.testing.assert_allclose(got, [np.linalg.norm(Xw[:, 0]) / np.linalg.norm(centred)], rtol=1e-12)
        assert 0.0 < got[0] < 1.0

    def test_a_later_covariate_is_measured_net_of_the_earlier_ones(self):
        from mlsynth.utils.covariate_adjustment import _unexplained_share
        frame = _block_panel()
        frame["x1"] = 0.9 * frame["x0"] + 0.1 * np.random.default_rng(3).normal(size=len(frame))
        X, Xw = self._within(frame, ["x0", "x1"])
        both = _unexplained_share(X, Xw)
        alone = _unexplained_share(X[:, 1:], Xw[:, 1:])
        assert both[1] < 0.5 * alone[0]
        np.testing.assert_allclose(both[0], _unexplained_share(X[:, :1], Xw[:, :1])[0], rtol=1e-12)

    def test_a_constant_column_has_share_zero(self):
        from mlsynth.utils.covariate_adjustment import _unexplained_share
        X = np.full((30, 1), 7.0)
        np.testing.assert_array_equal(_unexplained_share(X, np.zeros((30, 1))), [0.0])

    def test_no_columns(self):
        from mlsynth.utils.covariate_adjustment import _unexplained_share
        assert _unexplained_share(np.zeros((5, 0)), np.zeros((5, 0))).shape == (0,)

    @pytest.mark.parametrize("level", [0, 10 ** 6, 10 ** 9])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_it_agrees_with_exact_rational_arithmetic(self, level, seed):
        """On integer panels with a large level, a large shared part and a small part of the covariate's own.

        The exact share is found in rational arithmetic: the residual of the
        covariate on the unit and period indicators, by Gaussian elimination
        over fractions, with its squared norm over the centred squared norm.
        """
        from fractions import Fraction
        from mlsynth.utils.covariate_adjustment import _absorb, _unexplained_share
        rng = np.random.default_rng(seed)
        n, T = 4, 5
        u_all, t_all = np.repeat(np.arange(n), T), np.tile(np.arange(T), n)
        keep = ~((u_all < 1) & (t_all >= T - 2))
        u, t = u_all[keep], t_all[keep]
        shared = 1000 * rng.integers(-9, 10, size=n)[u] + 1000 * rng.integers(-9, 10, size=T)[t]
        own = rng.integers(-3, 4, size=len(u))
        x = (level + shared + own).astype(object)
        D = [[Fraction(int(u[r] == i)) for i in range(n)] + [Fraction(int(t[r] == j)) for j in range(1, T)]
             for r in range(len(u))]
        resid = _exact_residual(D, [Fraction(int(v)) for v in x])
        mean = sum(Fraction(int(v)) for v in x) / len(x)
        centred = sum((Fraction(int(v)) - mean) ** 2 for v in x)
        exact = float(sum(r * r for r in resid) / centred) ** 0.5
        xf = np.array([float(v) for v in x])[:, None]
        got = _unexplained_share(xf, _absorb(xf, u, t, n, T))[0]
        assert exact > 0.0
        np.testing.assert_allclose(got, exact, rtol=1e-6)


def _exact_residual(D, x):
    """Residual of ``x`` on the columns of ``D`` in rational arithmetic (normal equations, exact)."""
    k = len(D[0])
    A = [[sum(row[i] * row[j] for row in D) for j in range(k)] + [sum(row[i] * v for row, v in zip(D, x))]
         for i in range(k)]
    for c in range(k):
        pivot = next(r for r in range(c, k) if A[r][c] != 0)
        A[c], A[pivot] = A[pivot], A[c]
        A[c] = [v / A[c][c] for v in A[c]]
        for r in range(k):
            if r != c and A[r][c] != 0:
                A[r] = [a - A[r][c] * b for a, b in zip(A[r], A[c])]
    coef = [A[i][k] for i in range(k)]
    return [v - sum(c * d for c, d in zip(coef, row)) for row, v in zip(D, x)]


@settings(max_examples=60, deadline=None)
@given(seed=_seeds, n=st.integers(3, 10), T=st.integers(4, 14), n_treated=st.integers(0, 2),
       n_post=st.integers(1, 3), by=st.sampled_from(["unit", "period", "both", "constant"]),
       units=st.sampled_from(_UNITS))
def test_any_covariate_the_effects_explain_raises(seed, n, T, n_treated, n_post, by, units):
    from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
    level, size = units
    frame = _block_panel(seed, n=n, T=T, n_treated=n_treated, n_post=n_post)
    frame["weather"] = _fe_part(frame, by, level=level, size=size)
    spare = len(frame) - (frame["u"].nunique() + frame["t"].nunique() - 1)
    with pytest.raises(MlsynthEstimationError, match="weather" if spare else "0 degree"):
        twfe_covariate_beta(frame, "y", ["weather"], "u", "t")


@settings(max_examples=60, deadline=None)
@given(seed=_seeds, n=st.integers(3, 10), T=st.integers(4, 14), n_treated=st.integers(0, 2),
       n_post=st.integers(1, 3), level=st.sampled_from([0.0, 3.0, 1e5]),
       share=st.sampled_from([1.0, 1e-2, 1e-4]))
def test_any_covariate_with_variation_of_its_own_is_fitted(seed, n, T, n_treated, n_post, level, share):
    from mlsynth.utils.covariate_adjustment import twfe_covariate_beta
    frame = _block_panel(seed, n=n, T=T, n_treated=n_treated, n_post=n_post)
    own = np.random.default_rng(seed + 5).normal(size=len(frame))
    frame["x"] = _fe_part(frame, "both", level=level) + share * own
    frame["y"] = 2.0 * frame.attrs["a"][frame["u"]] + 3.0 * own
    if len(frame) - (frame["u"].nunique() + frame["t"].nunique() - 1) < 1:
        with pytest.raises(MlsynthEstimationError, match="0 degree"):
            twfe_covariate_beta(frame, "y", ["x"], "u", "t")
        return
    got = twfe_covariate_beta(frame, "y", ["x"], "u", "t")
    np.testing.assert_allclose(got, [3.0 / share], rtol=1e-4)


# --------------------------------------------------------------------------- the within transform, solved
def _codes(seed, n, T, pattern):
    """Unit and period codes of the rows a panel keeps, under one of three patterns of missing rows."""
    rng = np.random.default_rng(seed)
    u, t = np.repeat(np.arange(n), T), np.tile(np.arange(T), n)
    if pattern == "balanced":
        keep = np.ones(n * T, bool)
    elif pattern == "block":
        keep = ~((u < max(1, n // 4)) & (t >= T - max(1, T // 4)))
    elif pattern == "stair":
        keep = ~((u < max(1, n // 3)) & (t >= T - 1 - (u % max(2, T // 4))))
    else:
        keep = rng.random(n * T) > 0.35
        keep[np.arange(n) * T] = True
        keep[np.arange(T)] = True
    return u[keep], t[keep]


def _sweeps(x, u, t, count):
    """Alternating projections, run ``count`` times: the iteration the direct solve replaced."""
    out = np.array(x, dtype=float)
    cu, ct = np.bincount(u).astype(float), np.bincount(t).astype(float)
    for _ in range(count):
        out = out - (np.bincount(u, weights=out) / cu)[u]
        out = out - (np.bincount(t, weights=out) / ct)[t]
    return out


_PATTERNS = ["balanced", "block", "stair", "holes"]


class TestTheWithinTransformIsSolved:
    """The residual on the unit and period indicators is a linear solve, so it is solved.

    The iteration it replaced stopped when no entry moved by 1e-12, in the
    data's own units: at a scale of 1e-6 it stopped with one part in a million
    of an absorbed covariate left, and at 1e5 and above it never met the rule
    and ran its 200 sweeps on a balanced panel.
    """

    @pytest.mark.parametrize("pattern", _PATTERNS)
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_it_is_the_limit_of_the_alternating_projections(self, pattern, seed):
        from mlsynth.utils.covariate_adjustment import _absorb
        u, t = _codes(seed, 9, 12, pattern)
        x = np.random.default_rng(seed + 50).normal(size=len(u))
        np.testing.assert_allclose(_absorb(x, u, t, 9, 12), _sweeps(x, u, t, 4000), rtol=0, atol=1e-12)

    @pytest.mark.parametrize("pattern", _PATTERNS)
    @pytest.mark.parametrize("scale", [1e-9, 1e-6, 1e5, 1e9])
    def test_the_answer_does_not_depend_on_the_units(self, pattern, scale):
        from mlsynth.utils.covariate_adjustment import _absorb
        u, t = _codes(4, 9, 12, pattern)
        x = np.random.default_rng(54).normal(size=len(u))
        np.testing.assert_allclose(_absorb(scale * x, u, t, 9, 12), scale * _absorb(x, u, t, 9, 12),
                                   rtol=0, atol=1e-13 * scale)

    @pytest.mark.parametrize("pattern", _PATTERNS)
    @pytest.mark.parametrize("level", [10 ** 6, 10 ** 9, 10 ** 12])
    def test_a_large_level_costs_no_digits(self, pattern, level):
        """Integers, so that the level is added without rounding: the level is a constant the effects absorb."""
        from mlsynth.utils.covariate_adjustment import _absorb
        u, t = _codes(5, 9, 12, pattern)
        x = np.random.default_rng(55).integers(-50, 51, size=len(u)).astype(float)
        np.testing.assert_allclose(_absorb(level + x, u, t, 9, 12), _absorb(x, u, t, 9, 12), rtol=0, atol=1e-11)

    @pytest.mark.parametrize("pattern", _PATTERNS)
    def test_what_the_effects_explain_leaves_nothing(self, pattern):
        from mlsynth.utils.covariate_adjustment import _absorb
        u, t = _codes(6, 9, 12, pattern)
        rng = np.random.default_rng(56)
        x = 1e6 + 300.0 * rng.normal(size=9)[u] + 40.0 * rng.normal(size=12)[t]
        assert np.max(np.abs(_absorb(x, u, t, 9, 12))) < 1e-9

    @pytest.mark.parametrize("pattern", ["block", "stair", "holes"])
    @pytest.mark.parametrize("level", [0, 10 ** 6, 10 ** 9])
    def test_it_agrees_with_exact_rational_arithmetic(self, pattern, level):
        from fractions import Fraction
        from mlsynth.utils.covariate_adjustment import _absorb
        n, T = 4, 5
        u, t = _codes(7, n, T, pattern)
        rng = np.random.default_rng(57)
        x = level + 1000 * rng.integers(-9, 10, size=n)[u] + rng.integers(-30, 31, size=len(u))
        present_u, present_t = sorted(set(u)), sorted(set(t))
        D = [[Fraction(int(u[r] == i)) for i in present_u] + [Fraction(int(t[r] == j)) for j in present_t[1:]]
             for r in range(len(u))]
        exact = np.array([float(v) for v in _exact_residual(D, [Fraction(int(v)) for v in x])])
        assert np.max(np.abs(exact)) > 1.0
        np.testing.assert_allclose(_absorb(x.astype(float), u, t, n, T), exact, rtol=0, atol=1e-11)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_the_closed_form_of_a_balanced_panel_is_the_general_solve(self, seed):
        """On a balanced panel the two projections commute, so two centrings solve it; the solve agrees."""
        from mlsynth.utils.covariate_adjustment import _absorb
        u, t = _codes(seed, 9, 12, "balanced")
        x = 1e4 + np.random.default_rng(seed + 60).normal(size=len(u))
        closed = _absorb(x, u, t, 9, 12)
        solved = _absorb(x, u, t, 9, 12, closed_form=False)
        np.testing.assert_allclose(closed, solved, rtol=0, atol=1e-12)
        grid = x.reshape(9, 12)
        want = grid - grid.mean(1, keepdims=True) - grid.mean(0, keepdims=True) + grid.mean()
        np.testing.assert_allclose(closed, want.ravel(), rtol=0, atol=1e-10)

    @staticmethod
    def _counting(monkeypatch):
        """Count the graph searches the solve makes."""
        from mlsynth.utils import covariate_adjustment as module
        calls = []
        search = module.csgraph.connected_components

        def counted(*args, **kwargs):
            calls.append(1)
            return search(*args, **kwargs)

        monkeypatch.setattr(module.csgraph, "connected_components", counted)
        return calls

    @pytest.mark.parametrize("pattern", ["block", "stair", "holes"])
    def test_a_period_that_shares_a_unit_with_every_other_joins_them_without_a_search(self, pattern, monkeypatch):
        """Such a period is found by inspection of the system's zero pattern, and the panel is one component."""
        from mlsynth.utils.covariate_adjustment import _WithinSolve
        u, t = _codes(71, 9, 12, pattern)
        calls = self._counting(monkeypatch)
        solve = _WithinSolve(u, t)
        assert calls == []
        assert solve.rank == len(np.unique(u)) + len(np.unique(t)) - 1
        assert _WithinSolve(u, t, closed_form=False).rank == solve.rank
        assert calls == [1]

    def test_a_chain_and_a_panel_in_two_parts_are_searched(self, monkeypatch):
        """No period shares a unit with every other, so the components are found by the search."""
        from mlsynth.utils.covariate_adjustment import _WithinSolve
        calls = self._counting(monkeypatch)
        u = np.repeat(np.arange(12), 2)
        t = u // 2 + np.tile([0, 1], 12)
        assert _WithinSolve(u, t).rank == 12 + 7 - 1
        u2, t2 = np.concatenate([u, u + 12]), np.concatenate([t, t + 7])
        assert _WithinSolve(u2, t2).rank == 24 + 14 - 2
        assert calls == [1, 1]

    @pytest.mark.parametrize("pattern", ["block", "stair", "holes"])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_the_inspection_and_the_search_give_the_same_residual(self, pattern, seed):
        """One component either way, with the same effect held at zero: the same arithmetic, digit for digit."""
        from mlsynth.utils.covariate_adjustment import _absorb
        u, t = _codes(seed, 9, 12, pattern)
        x = 1e4 + np.random.default_rng(seed + 80).normal(size=len(u))
        assert np.array_equal(_absorb(x, u, t, 9, 12), _absorb(x, u, t, 9, 12, closed_form=False))

    @pytest.mark.parametrize("pattern", ["balanced", "block", "holes"])
    def test_a_missing_value_comes_back_as_one(self, pattern):
        """The entry that rejects missing values is the fit's; the transform passes them through."""
        from mlsynth.utils.covariate_adjustment import _absorb
        u, t = _codes(72, 6, 7, pattern)
        x = np.random.default_rng(72).normal(size=len(u))
        x[4] = np.nan
        assert not np.isfinite(_absorb(x, u, t, 6, 7)).all()

    def test_more_periods_than_units_and_the_reverse(self):
        from mlsynth.utils.covariate_adjustment import _absorb
        for n, T in ((4, 15), (15, 4)):
            u, t = _codes(8, n, T, "holes")
            x = np.random.default_rng(58).normal(size=len(u))
            np.testing.assert_allclose(_absorb(x, u, t, n, T), _sweeps(x, u, t, 4000), rtol=0, atol=1e-12)

    def test_two_panels_that_share_nothing_are_solved_apart(self):
        from mlsynth.utils.covariate_adjustment import _absorb
        u1, t1 = _codes(9, 5, 6, "holes")
        u2, t2 = _codes(10, 4, 7, "block")
        rng = np.random.default_rng(59)
        x1, x2 = rng.normal(size=len(u1)), 1e3 + rng.normal(size=len(u2))
        u, t = np.concatenate([u1, u2 + 5]), np.concatenate([t1, t2 + 6])
        got = _absorb(np.concatenate([x1, x2]), u, t, 9, 13)
        np.testing.assert_allclose(got[:len(u1)], _absorb(x1, u1, t1, 5, 6), rtol=0, atol=1e-12)
        np.testing.assert_allclose(got[len(u1):], _absorb(x2, u2, t2, 4, 7), rtol=0, atol=1e-12)

    def test_a_cell_observed_twice(self):
        from mlsynth.utils.covariate_adjustment import _absorb
        u, t = _codes(11, 6, 7, "block")
        u, t = np.concatenate([u, u[:9]]), np.concatenate([t, t[:9]])
        x = np.random.default_rng(61).normal(size=len(u))
        np.testing.assert_allclose(_absorb(x, u, t, 6, 7), _sweeps(x, u, t, 4000), rtol=0, atol=1e-12)

    def test_a_full_panel_with_a_few_cells_twice_is_not_taken_for_a_balanced_one(self):
        from mlsynth.utils.covariate_adjustment import _absorb
        u, t = _codes(16, 6, 7, "balanced")
        u, t = np.concatenate([u, u[[0, 9, 20, 33, 41]]]), np.concatenate([t, t[[0, 9, 20, 33, 41]]])
        x = np.random.default_rng(66).normal(size=len(u))
        np.testing.assert_allclose(_absorb(x, u, t, 6, 7), _sweeps(x, u, t, 4000), rtol=0, atol=1e-12)

    def test_large_effects_cost_no_digits_on_a_chain_of_periods(self):
        """Units ``2j`` and ``2j + 1`` are seen in periods ``j`` and ``j + 1`` only: the periods form a chain.

        The system's condition number grows with the square of the chain's
        length, in the hundreds here, and one solve leaves that many rounding
        units of the effects in the residual. Integers, with two rows to a
        unit, so that the first centring is exact and the second solve is the
        only thing between the first one's rounding and the answer.
        """
        from mlsynth.utils.covariate_adjustment import _absorb
        links = 30
        u = np.repeat(np.arange(2 * links), 2)
        t = u // 2 + np.tile([0, 1], 2 * links)
        rng = np.random.default_rng(67)
        small = rng.integers(-50, 51, size=len(u)).astype(float)
        effects = (2.0 ** 40 * rng.integers(-9, 10, size=2 * links))[u] \
            + (2.0 ** 40 * rng.integers(-9, 10, size=links + 1))[t]
        want = _absorb(small, u, t, 2 * links, links + 1)
        assert np.max(np.abs(want)) > 1.0
        np.testing.assert_allclose(want, _sweeps(small, u, t, 20000), rtol=0, atol=1e-9)
        np.testing.assert_allclose(_absorb(effects + small, u, t, 2 * links, links + 1), want, rtol=0, atol=1e-9)

    def test_a_balanced_panel_with_every_cell_twice_is_not_taken_for_one_with_missing_cells(self):
        from mlsynth.utils.covariate_adjustment import _absorb
        u, t = _codes(12, 4, 6, "balanced")
        u, t = np.concatenate([u[:12], u[:12]]), np.concatenate([t[:12], t[:12]])
        x = np.random.default_rng(62).normal(size=len(u))
        np.testing.assert_allclose(_absorb(x, u, t, 4, 6), _sweeps(x, u, t, 4000), rtol=0, atol=1e-12)

    def test_codes_with_gaps(self):
        from mlsynth.utils.covariate_adjustment import _absorb
        u, t = _codes(13, 5, 6, "block")
        x = np.random.default_rng(63).normal(size=len(u))
        np.testing.assert_allclose(_absorb(x, 3 * u + 2, 5 * t + 1, 20, 40), _absorb(x, u, t, 5, 6), rtol=0, atol=1e-13)

    @pytest.mark.parametrize("shape", [(1, 6), (6, 1), (1, 1)])
    def test_one_unit_or_one_period_leaves_nothing(self, shape):
        from mlsynth.utils.covariate_adjustment import _absorb
        n, T = shape
        u, t = _codes(14, n, T, "balanced")
        x = 5.0 + np.random.default_rng(64).normal(size=len(u))
        assert np.max(np.abs(_absorb(x, u, t, n, T))) < 1e-13

    def test_no_rows(self):
        from mlsynth.utils.covariate_adjustment import _absorb
        empty = np.zeros(0, dtype=int)
        assert _absorb(np.zeros(0), empty, empty, 0, 0).shape == (0,)
        assert _absorb(np.zeros((0, 3)), empty, empty, 0, 0).shape == (0, 3)

    def test_a_matrix_column_is_the_vector_answer_exactly(self):
        from mlsynth.utils.covariate_adjustment import _absorb
        u, t = _codes(15, 7, 9, "holes")
        X = np.random.default_rng(65).normal(size=(len(u), 3)) * np.array([1e-6, 1.0, 1e7])
        got = _absorb(X, u, t, 7, 9)
        for j in range(3):
            np.testing.assert_array_equal(got[:, j], _absorb(X[:, j], u, t, 7, 9))


@settings(max_examples=80, deadline=None)
@given(seed=_seeds, n=st.integers(1, 9), T=st.integers(1, 11), pattern=st.sampled_from(_PATTERNS),
       scale=st.sampled_from([1e-8, 1.0, 1e8]), level=st.sampled_from([0.0, 1e6]))
def test_the_within_transform_is_the_residual_on_the_indicators(seed, n, T, pattern, scale, level):
    """Three facts that define it: no unit sum, no period sum, and what it removed is a unit part plus a period part."""
    from mlsynth.utils.covariate_adjustment import _absorb
    u, t = _codes(seed, n, T, pattern)
    x = scale * (level + np.random.default_rng(seed + 70).normal(size=len(u)))
    out = _absorb(x, u, t, n, T)
    assert out.shape == x.shape
    if not len(u):
        return
    tol = 1e-9 * scale * max(1.0, level)
    assert np.max(np.abs(np.bincount(u, weights=out))) <= tol * len(u)
    assert np.max(np.abs(np.bincount(t, weights=out))) <= tol * len(u)
    np.testing.assert_allclose(_absorb(out, u, t, n, T), out, rtol=0, atol=tol)
    np.testing.assert_allclose(_absorb(x - out, u, t, n, T), 0.0, rtol=0, atol=tol)


@settings(max_examples=120, deadline=None)
@given(seed=_seeds, n=st.integers(1, 8), T=st.integers(1, 8), kept=st.sampled_from([0.15, 0.3, 0.6, 0.9]))
def test_the_shortcuts_and_the_general_solve_agree_on_any_panel(seed, n, T, kept):
    """Sparse panels included: several components, chains, a lone cell.

    The closed form of a balanced panel and the inspection for one component
    are cases of the general solve, so they give its rank and its residual. The
    rank is checked against the indicator matrix's own.
    """
    from mlsynth.utils.covariate_adjustment import _WithinSolve
    rng = np.random.default_rng(seed)
    keep = rng.random(n * T) < kept
    keep[rng.integers(n * T)] = True
    u, t = np.repeat(np.arange(n), T)[keep], np.tile(np.arange(T), n)[keep]
    x = 1e3 + rng.normal(size=len(u))
    short, general = _WithinSolve(u, t), _WithinSolve(u, t, closed_form=False)
    indicators = np.column_stack([u[:, None] == np.unique(u), t[:, None] == np.unique(t)]).astype(float)
    assert short.rank == general.rank == np.linalg.matrix_rank(indicators)
    np.testing.assert_allclose(short.residual(x), general.residual(x), rtol=0, atol=1e-10)
