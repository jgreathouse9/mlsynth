"""Leave-one-period-out ridge CV from one factorization of the matching matrix.

``cross_validate`` scores each ridge penalty by holding out one period at a time
(augsynth's ``get_lambda_errors``): refit the simplex base weights on the other
periods, add the ridge correction fitted there, and score the held-out period.
The base weights have no closed form and are refitted per fold. The ridge part
does: it is ridge regression of the base residual ``r = A - B W`` on the donor
rows, and a held-out ridge error is ``(r_v - (H r)_v) / (1 - H_vv)`` with
``H = B (B'B + lambda I)^{-1} B'``, so one SVD of the full matrix serves every
fold and every penalty, where the per-fold form factors each fold again.

The tests hold the closed form to the per-fold form (equal to rounding, the
same penalty chosen), to exact rational arithmetic on ill-conditioned panels (at
least as accurate as the per-fold form), and to the dispatcher's conditions
(one-period holdout, positive penalties, a row count whose factor fits in memory).
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mlsynth.utils.solvers import ridge_augment as ra
from mlsynth.utils.solvers.ridge_augment import (
    best_lambda, build_matching, cross_validate, generate_lambdas, simplex_qp)


def _panel(seed, m, J, *, shared=1.0, spread=1.0, level=0.0, noise=0.3):
    """A centred matching problem as ridge_augment builds it: donors sharing a
    common path of size ``shared`` and differing by ``spread``, at ``level``."""
    rng = np.random.default_rng(seed)
    common = rng.standard_normal(m) * shared
    Y0 = level + common[:, None] + rng.standard_normal((m, J)) * spread
    y = Y0 @ rng.dirichlet(np.ones(J)) + rng.standard_normal(m) * noise
    return build_matching(y - y.mean(), Y0 - Y0.mean(axis=0), None, None)


def _gamma(n):
    u = 2.0 ** -53
    return n * u / (1.0 - n * u)


def _allowance(B, folds, lambdas, sq):
    """What rounding the data alone permits each squared held-out error ``sq``.

    Both forms build the base residual ``r = A - B W`` in floating point, and
    neither can remove that rounding. Each component is a ``c - x'y`` of ``J``
    terms, so by Rump (2010), "Verification methods: rigorous results using
    floating-point arithmetic", Acta Numerica 19, Theorem 2.1, eq. (2.6),
    p. 303 (no underflow), ``|fl(r_i) - r_i| <= gamma_J (|B| |W|)_i`` with
    ``gamma_n = n u / (1 - n u)``, ``u = 2^-53``. A held-out error is linear in
    ``r``: ``e_v = g'r`` with ``g = (I - H) e_v / (1 - H_vv)``, so
    ``|e_hat - e| <= |g|' rho = de`` and ``|e_hat^2 - e^2| <= 2 |e| de + de^2``.
    (``g`` is computed in floating point; it scales a tolerance.) On a panel
    whose simplex fit is exact, ``e`` is 7e-13 on data of 0.2, and both forms
    get ``e^2`` to 1e-5 relative for this reason alone."""
    m, J = B.shape
    U, S, _ = np.linalg.svd(B, full_matrices=True)
    out = np.empty_like(sq)
    for i, (v, W) in enumerate(folds):
        rho = _gamma(J) * (np.abs(B) @ np.abs(W))
        for k, lam in enumerate(lambdas):
            f = np.ones(m)
            f[:S.size] = lam / (S ** 2 + lam)
            g = (U[v] * f) @ U.T                 # row v of I - H
            de = float(np.abs(g) @ rho) / g[v]   # g[v] = 1 - H_vv > 0
            out[i, k] = 2.0 * np.sqrt(sq[i, k]) * de + de ** 2
    return out


def _both(B, A, lambdas):
    folds = ra._cv_fold_weights(simplex_qp, B, A, holdout_len=1, warm_start_base=True)
    return (ra._held_out_errors_per_fold(B, A, folds, lambdas),
            ra._held_out_errors_closed(B, A, folds, lambdas), folds)


# ---------------------------------------------------------------- smoke

def test_smoke_cross_validate_takes_the_closed_form():
    B, A = _panel(0, 40, 8)
    lam = generate_lambdas(B)
    lams, mean, se = cross_validate(simplex_qp, B, A, lam)
    assert mean.shape == se.shape == lam.shape
    assert np.all(np.isfinite(mean)) and np.all(se >= 0)


# ---------------------------------------------------------------- unit

def test_augsynths_folds_leave_the_last_period_in():
    """augsynth holds out periods 1 .. m-1, never the last one: m - 1 folds."""
    B, A = _panel(1, 12, 4)
    folds = ra._cv_fold_weights(simplex_qp, B, A, holdout_len=1, warm_start_base=True)
    assert [h for h, _ in folds] == list(range(11))


def test_each_fold_is_seeded_with_the_previous_folds_weights():
    """The folds differ by one row, so each base solve starts from the last."""
    B, A = _panel(12, 15, 5)
    seen = []

    def base(b, a, warm_start=None):
        seen.append(None if warm_start is None else np.array(warm_start))
        return simplex_qp(b, a, warm_start=warm_start)

    folds = ra._cv_fold_weights(base, B, A, holdout_len=1, warm_start_base=True)
    assert seen[0] is None and len(seen) == len(folds) == 14
    assert all(np.array_equal(seen[i], folds[i - 1][1]) for i in range(1, len(folds)))


def test_a_solver_whose_signature_cannot_be_read_is_refitted_cold():
    """inspect.signature raises on some callables; those are called without a
    warm start, not refused."""
    B, A = _panel(14, 12, 4)

    class Opaque:
        __signature__ = "not a signature"        # inspect.signature raises

        def __call__(self, b, a):
            return simplex_qp(b, a)

    with pytest.raises((TypeError, ValueError)):
        __import__("inspect").signature(Opaque())
    got = ra._cv_fold_weights(Opaque(), B, A, holdout_len=1, warm_start_base=True)
    want = ra._cv_fold_weights(simplex_qp, B, A, holdout_len=1, warm_start_base=False)
    assert [h for h, _ in got] == [h for h, _ in want]
    for (_, w1), (_, w2) in zip(got, want):
        np.testing.assert_allclose(w1, w2, atol=1e-12)


def test_closed_form_equals_the_per_fold_form_on_a_panel():
    B, A = _panel(2, 60, 20)
    lam = generate_lambdas(B)
    per_fold, closed, _ = _both(B, A, lam)
    np.testing.assert_allclose(closed, per_fold, rtol=1e-9, atol=1e-12 * per_fold.max())


def test_cross_validate_is_the_per_fold_answer():
    B, A = _panel(3, 50, 12)
    lam = generate_lambdas(B)
    folds = ra._cv_fold_weights(simplex_qp, B, A, holdout_len=1, warm_start_base=True)
    errs = ra._held_out_errors_per_fold(B, A, folds, lam)
    _, mean, se = cross_validate(simplex_qp, B, A, lam)
    np.testing.assert_allclose(mean, errs.mean(axis=0), rtol=1e-9)
    np.testing.assert_allclose(se, errs.std(axis=0, ddof=1) / np.sqrt(len(folds)), rtol=1e-7)


# ---------------------------------------------------------------- properties

@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10 ** 6), m=st.integers(3, 45), J=st.integers(1, 30),
       shared=st.sampled_from([1.0, 1e3]), spread=st.sampled_from([1e-3, 1.0]),
       level=st.sampled_from([0.0, 1e4]))
def test_property_closed_form_is_the_per_fold_form(seed, m, J, shared, spread, level):
    """Over short and long, wide and narrow panels, shared paths, small spreads and
    levels: the same held-out errors to rounding and the same penalty chosen."""
    B, A = _panel(seed, m, J, shared=shared, spread=spread, level=level)
    lam = generate_lambdas(B)
    if not np.any(lam > 0):
        return                                   # no rank: ridge_augment skips CV
    per_fold, closed, folds = _both(B, A, lam)
    # The rounding both forms share (_allowance), and the per-fold form's own:
    # at the smallest penalties a wide panel's per-fold ridge nearly
    # interpolates, and its held-out step A_v - (W + beta)'b_v subtracts terms
    # the size of the fitted values, so that rounding scales with the curve's
    # largest values (1e-9 of them), not with each cell.
    tol = 1e-6 * per_fold + 2.0 * _allowance(B, folds, lam, per_fold) + 1e-9 * per_fold.max()
    assert np.all(np.abs(closed - per_fold) <= tol)
    if _decided_by_rounding(per_fold, float(np.abs(closed - per_fold).max())):
        return                                   # the pick is rounding in both forms
    n = per_fold.shape[0]
    se = (lambda e: e.std(axis=0, ddof=1 if n > 1 else 0) / np.sqrt(n))
    assert best_lambda(lam, closed.mean(0), se(closed)) == best_lambda(
        lam, per_fold.mean(0), se(per_fold))


def _decided_by_rounding(errs, d):
    """Whether moving every squared error by up to ``d`` can change the 1-SE
    choice. The means move by at most ``d``, and each standard error by at most
    ``d`` (a standard deviation over ``n`` folds by ``d sqrt(n / (n - 1))``, then
    divided by ``sqrt(n)``). So the minimum can sit at any penalty within ``2d``
    of it, and the threshold anywhere in ``[min + se_lo - 2d, min + se_hi + 2d]``
    over those penalties' standard errors. A penalty whose mean is within ``d``
    of that band can fall on either side; when one does, two curves that agree
    to ``d`` may choose differently, and the choice is rounding in either form,
    not a difference between them."""
    mean = errs.mean(axis=0)
    n = errs.shape[0]
    se = errs.std(axis=0, ddof=1 if n > 1 else 0) / np.sqrt(n)
    low = mean.min()
    near = mean <= low + 2.0 * d
    lo, hi = low + se[near].min() - 2.0 * d, low + se[near].max() + 2.0 * d
    return bool(np.any((mean >= lo - d) & (mean <= hi + d)))


# ---------------------------------------------------------------- invariant 9

def _exact_held_out(B, A, W, v, lam):
    """r_v - b_v' beta with beta = (B_t'B_t + lam I)^{-1} B_t' r_t, in rationals."""
    m, J = B.shape
    Bq = [[Fraction(x) for x in row] for row in B]
    r = [Fraction(A[i]) - sum(Bq[i][j] * Fraction(W[j]) for j in range(J)) for i in range(m)]
    rows = [i for i in range(m) if i != v]
    L = Fraction(lam)
    G = [[sum(Bq[i][a] * Bq[i][b] for i in rows) + (L if a == b else 0) for b in range(J)]
         for a in range(J)]
    rhs = [sum(Bq[i][a] * r[i] for i in rows) for a in range(J)]
    for c in range(J):
        p = next(i for i in range(c, J) if G[i][c] != 0)
        G[c], G[p] = G[p], G[c]
        rhs[c], rhs[p] = rhs[p], rhs[c]
        for i in range(J):
            if i != c and G[i][c] != 0:
                f = G[i][c] / G[c][c]
                G[i] = [G[i][k] - f * G[c][k] for k in range(J)]
                rhs[i] -= f * rhs[c]
    beta = [rhs[i] / G[i][i] for i in range(J)]
    return r[v] - sum(Bq[v][j] * beta[j] for j in range(J))


def test_no_less_accurate_than_the_per_fold_form_on_ill_conditioned_panels():
    """Centred panels whose donors share a path up to 1e6 times their spread, at
    levels up to 1e6, against exact rational arithmetic at penalties from 1e-8 of
    the top squared singular value up: the CV mean the penalty choice rests on
    errs by at most 1e-7 relative, and over the family by no more than twice the
    per-fold form's worst, each beyond what rounding the data permits
    (``_allowance``). (Measured on this family, plain relative error: 1.2e-5
    closed and 1.3e-5 per fold, both on the one panel whose simplex fit is
    exact; 6.0e-10 closed and 1.5e-8 per fold on the other 29.)"""
    rng = np.random.default_rng(1)
    worst = {"closed": 0.0, "per_fold": 0.0}
    for _ in range(30):
        m, J = int(rng.integers(4, 9)), int(rng.integers(2, 6))
        B, A = _panel(int(rng.integers(1e6)), m, J, shared=10 ** rng.uniform(0, 6),
                      spread=10 ** rng.uniform(-6, 0), level=10 ** rng.uniform(0, 6),
                      noise=10 ** rng.uniform(-8, -1))
        smax2 = np.linalg.svd(B, compute_uv=False)[0] ** 2
        lam = np.array([smax2 * 1e-8, smax2 * 1e-4, smax2])
        per_fold, closed, folds = _both(B, A, lam)
        exact = np.array([[float(_exact_held_out(B, A, W, v, l) ** 2) for l in lam]
                          for v, W in folds])
        ref = exact.mean(axis=0)
        allow = _allowance(B, folds, lam, exact).mean(axis=0)
        for name, got in (("closed", closed), ("per_fold", per_fold)):
            err = np.abs(got.mean(axis=0) - ref)
            worst[name] = max(worst[name], float(np.max(err / (ref + allow))))
            if name == "closed":
                assert np.all(err <= 1e-7 * ref + allow)
    assert worst["closed"] <= 2.0 * worst["per_fold"] + 1e-15


@pytest.mark.parametrize("ratio", [1e-8, 1e-12])
def test_the_denominator_keeps_its_accuracy_where_the_leverage_is_one(ratio):
    """With no more periods than donors every row's leverage is 1, and
    ``1 - H_vv`` is about ``lambda / S^2``: at the grid's floor (1e-8, the
    default ``lambda_min_ratio``) and below it. Formed as a sum of non-negative
    terms it holds full accuracy against exact rationals (measured 1e-14);
    formed as one minus the leverage, Golub and Van Loan's (6.1.19), it loses
    ``u / 1e-8``: 7.4e-8 relative at the floor and 1.1e-3 at 1e-12."""
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(6):
        m, J = int(rng.integers(4, 7)), int(rng.integers(7, 11))
        B, A = rng.standard_normal((m, J)), rng.standard_normal(m)
        lam = np.array([np.linalg.svd(B, compute_uv=False)[0] ** 2 * ratio])
        folds = ra._cv_fold_weights(simplex_qp, B, A, holdout_len=1, warm_start_base=True)
        exact = np.array([[float(_exact_held_out(B, A, W, v, lam[0]) ** 2)] for v, W in folds])
        got = ra._held_out_errors_closed(B, A, folds, lam)
        worst = max(worst, float(np.max(np.abs(got - exact) / exact)))
    assert worst <= 1e-11


def test_a_block_holdout_is_scored_on_its_whole_block():
    """The per-fold form against the fold loop written out: hold out rows
    ``i .. i + h - 1``, fit the ridge on the rest, sum the squared errors over
    the block."""
    B, A = _panel(13, 20, 6)
    lam = generate_lambdas(B)
    h = 3
    folds = ra._cv_fold_weights(simplex_qp, B, A, holdout_len=h, warm_start_base=True)
    want = []
    for (B_t, B_v, A_t, A_v), (_, W) in zip(ra._HoldoutSplitter(B, A, holdout_len=h), folds):
        W_aug = W[None, :] + ra.solve_ridge_path(A_t, B_t, W, lam)
        want.append(np.sum((A_v[None, :] - W_aug @ B_v.T) ** 2, axis=1))
    got = ra._held_out_errors_per_fold(B, A, folds, lam)
    assert len(folds) == 17 and got.tobytes() == np.asarray(want).tobytes()


# ---------------------------------------------------------------- dispatch

@pytest.fixture
def spy(monkeypatch):
    calls = []
    real = ra._held_out_errors_closed
    monkeypatch.setattr(ra, "_held_out_errors_closed",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def test_a_one_period_holdout_takes_the_closed_form(spy):
    B, A = _panel(4, 30, 6)
    cross_validate(simplex_qp, B, A, generate_lambdas(B))
    assert spy == [1]


def test_a_longer_holdout_takes_the_per_fold_form(spy):
    B, A = _panel(5, 30, 6)
    lam = generate_lambdas(B)
    _, mean, _ = cross_validate(simplex_qp, B, A, lam, holdout_len=2)
    folds = ra._cv_fold_weights(simplex_qp, B, A, holdout_len=2, warm_start_base=True)
    want = ra._held_out_errors_per_fold(B, A, folds, lam).mean(axis=0)
    assert spy == [] and mean.tobytes() == want.tobytes()


def test_a_zero_penalty_takes_the_per_fold_form(spy):
    B, A = _panel(6, 30, 6)
    cross_validate(simplex_qp, B, A, np.array([0.0, 1.0, 10.0]))
    assert spy == []


def test_a_panel_too_long_to_factor_whole_takes_the_per_fold_form(spy, monkeypatch):
    monkeypatch.setattr(ra, "_CV_CLOSED_MAX_ROWS", 20)
    B, A = _panel(7, 30, 6)
    cross_validate(simplex_qp, B, A, generate_lambdas(B))
    assert spy == []


def test_a_base_solver_without_warm_start_is_still_supported(spy):
    B, A = _panel(8, 25, 5)
    lam = generate_lambdas(B)
    _, mean, _ = cross_validate(lambda b, a: simplex_qp(b, a), B, A, lam)
    _, want, _ = cross_validate(simplex_qp, B, A, lam, warm_start_base=False)
    np.testing.assert_allclose(mean, want, rtol=1e-9)


# ---------------------------------------------------------------- edges

@pytest.mark.parametrize("m,J", [(2, 3), (3, 1), (5, 12), (40, 1)])
def test_edge_shapes_agree(m, J):
    """One fold, one donor, more donors than periods, a single long donor.
    ``build_matching`` centres a single donor to zero (ridge_augment skips CV
    there), so the one-column matrices are drawn directly: the closed form's
    arithmetic with one singular value and an (m - 1)-dimensional complement."""
    if J == 1:
        rng = np.random.default_rng(9)
        B, A = rng.standard_normal((m, 1)), rng.standard_normal(m)
    else:
        B, A = _panel(9, m, J)
    lam = generate_lambdas(B)
    assert np.all(lam > 0)
    per_fold, closed, _ = _both(B, A, lam)
    np.testing.assert_allclose(closed, per_fold, rtol=1e-8, atol=1e-12 * max(1.0, per_fold.max()))


def test_collinear_donors_agree():
    B, A = _panel(10, 30, 5)
    B = np.hstack([B, B[:, :2]])                 # two donors repeated
    lam = generate_lambdas(B)
    per_fold, closed, _ = _both(B, A, lam)
    np.testing.assert_allclose(closed, per_fold, rtol=1e-7, atol=1e-12 * per_fold.max())


# ---------------------------------------------------------------- failure

def test_a_curve_with_no_finite_point_is_reported():
    with pytest.raises(Exception, match="non-finite"):
        best_lambda(np.array([1.0, 2.0]), np.array([np.nan, np.nan]), np.array([0.0, 0.0]))


def test_the_augmented_weights_are_unchanged_end_to_end():
    """ridge_augment_weights picks the same penalty and returns the same weights
    to rounding through the closed form as through the per-fold form."""
    rng = np.random.default_rng(11)
    Y0 = 50 + rng.standard_normal((70, 15)).cumsum(axis=0)
    y = Y0[:, :4].mean(axis=1) + rng.standard_normal(70)
    fast = ra.ridge_augment_weights(y, Y0)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ra, "_CV_CLOSED_MAX_ROWS", 0)
        slow = ra.ridge_augment_weights(y, Y0)
    assert fast.lambda_ == slow.lambda_
    np.testing.assert_allclose(fast.W, slow.W, rtol=0, atol=1e-10)
