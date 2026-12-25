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
