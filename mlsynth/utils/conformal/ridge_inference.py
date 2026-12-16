"""Conformal test inversion for synthetic control (Chernozhukov, Wuthrich & Zhu
2021; augsynth ``inf_type="conformal"``, the package default, applies it to ASCM
-- Ben-Michael, Feller & Rothstein 2021, §5.4).

For a sharp null ``H0: tau = tau0`` the procedure subtracts ``tau0`` from the
treated post-treatment outcomes, **refits** the control treating the (adjusted)
post periods as additional matching periods, and asks whether the post-treatment
residual "conforms" with the pre-treatment residuals -- comparing the post-block
test statistic ``(sum|x|^q / sqrt(n))^(1/q)`` against permutations of the
residual path.

Two products, mirroring augsynth:

* :func:`conformal_pvalue` -- the joint-null p-value (the ``( p )`` printed next
  to the Average ATT). The treated outcomes are unchanged (``tau0 = 0``), the
  control is refit on **all** periods, and the post-block statistic is compared
  to ``ns`` i.i.d. permutations of the residuals.
* :func:`conformal_intervals` -- per-period confidence intervals (Eq. 29) by
  inverting the test on a grid of nulls for each post period.

Two things decide whether the test has any power, and both are the caller's:

``refit``
    Which control the null refit uses -- the simplex synthetic control
    (``"sc"``, the procedure as published, and ``scinference``'s
    ``estimation_method = "sc"``) or the ridge-augmented one (``"ridge"``, the
    default here, which is what augsynth's conformal mode is defined on). It
    should match the estimator whose effect is being tested; the reasoning is in
    :mod:`mlsynth.utils.conformal.refit`, which owns the choice.

``lambda_``
    Whether the ridge penalty is pinned at the fitted value or re-selected. Not
    a performance knob. Re-selection cross-validates on the conformal matching
    window, which *includes the post block*, and on the Swedish carbon tax panel
    that picks a penalty around 0.1 where the pre-period fit picks 688 -- the
    augmentation is then free to re-level the treated series, absorbing the
    effect into the pre-period residuals the test calibrates against. The
    p-value reads 0.348 whether the injected effect is 5 or 100. Pass the fitted
    penalty, as augsynth does.

Two more choices matter for a band on a total, and both default to the
behaviour above:

``statistic``
    ``"sq"`` is ``(sum|u|^q / sqrt(n))^(1/q)``. ``"signed"`` is
    ``|sum u| / sqrt(n)``, Chernozhukov, Wuthrich and Zhu's Remark 1 statistic
    for the average effect. Under a constant-effect null the signed statistic's
    observed value depends on the post-period effects only through their total,
    where ``S_q`` grows with every departure from a constant path. On a MAREX
    design with independent factors and a ramp-shaped effect, the 95% ``S_1``
    band covers the total 11% of the time and the signed band 99.7%.

``reference_start``
    The first period whose residual enters the permutation reference; the refit
    still matches on every period. A design chosen on an early stretch leaves
    smaller residuals there -- 30% smaller in mean square on MAREX's fitting
    periods -- and a reference that includes them understates the post block's
    spread, by a factor of 1.17 on independent factors and 1.59 on factors with
    autocorrelation 0.8. Starting the reference after that stretch keeps it out.
    The measurements are in ``benchmarks/studies/marex_cumulative_conformal/``.
"""

from __future__ import annotations

import functools
import numbers
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ...exceptions import MlsynthConfigError, MlsynthDataError
from .inversion import confidence_set_bounds
from .refit import CONFORMAL_REFIT_RULES, conformal_refit_gaps
from ..solvers.ridge_augment import ridge_augment_weights


#: Test statistics the inversion takes: ``"sq"``, ``(sum|x|^q / sqrt(n))^(1/q)``
#: (augsynth's, at ``q = 1``), and ``"signed"``, ``|sum x| / sqrt(n)`` (CWZ's
#: Remark 1).
CONFORMAL_STATISTICS = ("sq", "signed")


def _check_statistic(statistic, q):
    """Return ``statistic`` if it is one on offer and ``q`` does not contradict it."""
    if not isinstance(statistic, str) or statistic not in CONFORMAL_STATISTICS:
        raise MlsynthConfigError(
            f"statistic must be one of {CONFORMAL_STATISTICS}; got {statistic!r}.")
    if statistic == "signed" and q != 1.0:
        raise MlsynthConfigError(
            f"q sets the norm of the 'sq' statistic and has no meaning for "
            f"'signed'; got q={q!r}.")
    return statistic


def _check_reference_start(reference_start, pre):
    """Return the first referenced period, which must leave a pre-period in."""
    if isinstance(reference_start, bool) or not isinstance(
            reference_start, (int, np.integer)):
        raise MlsynthConfigError(
            f"reference_start must be an int; got {reference_start!r}.")
    if not 0 <= int(reference_start) < int(pre):
        raise MlsynthConfigError(
            f"reference_start must leave at least one pre-period in the "
            f"reference, 0 <= reference_start < pre = {pre}; got "
            f"{reference_start}.")
    return int(reference_start)


def _stat(x: np.ndarray, q: float = 1.0, statistic: str = "sq") -> float:
    """Conformal test statistic: ``S_q`` (augsynth q=1) or the signed sum."""
    x = np.asarray(x, dtype=float)
    if statistic == "signed":
        return float(abs(np.sum(x)) / np.sqrt(x.size))
    return float((np.sum(np.abs(x) ** q) / np.sqrt(x.size)) ** (1.0 / q))


#: Largest iid permutation index kept in the cache, in entries (``ns * n``):
#: 16 MiB of indices. A larger reference draws its index on every call.
_PERMUTATION_CACHE_MAX_ENTRIES = 1 << 21


def _draw_permutation_index(n, ns, seed):
    """``ns`` permutations of ``range(n)``, drawn as the iid reference draws them."""
    rng = np.random.default_rng(seed)
    idx = np.empty((ns, n), dtype=np.intp)
    for i in range(ns):
        idx[i] = rng.permutation(n)
    return idx


@functools.lru_cache(maxsize=4)
def _permutation_index(n, ns, seed):
    """The iid reference's permutations for ``(n, ns, seed)``, drawn once.

    Every call of a test-inversion sweep or a design scan shares the path
    length, the draw count and the seed, so they share the permutations: on
    GeoLift's walkthrough 330 calls drew the same 1,000 permutations, 3.7 ms a
    call, against 0.09 ms to gather through a cached index. Read-only, since
    every later call reads it. ``seed`` is a Python int here (see
    :func:`_reference_stats`).
    """
    idx = _draw_permutation_index(n, ns, seed)
    idx.flags.writeable = False
    return idx


def _reference_stats(resids, post_slice, q, *, conformal_type, ns, seed,
                     statistic="sq"):
    """Reference statistics for the conformal test (augsynth's permutation set).

    ``"iid"`` draws ``ns`` random permutations of the residual path;
    ``"block"`` uses the ``T`` **cyclic shifts** of the path (the moving-block
    scheme, ``resids[(0:T-1+j) %% T]`` in augsynth) -- deterministic, preserving
    serial dependence. The post-block statistic is taken on ``post_slice`` of
    each permuted/shifted path.

    The block family is one gather, not ``T`` rolls: ``np.roll(u, s)[post]`` is
    ``u[(post - s) % T]``, so every shift's post block is a row of a single
    ``(T, |post|)`` fancy index. That is ~70x faster per call, and test
    inversion calls this once per candidate effect.

    The gather runs only at ``q == 1``. The statistic raises to ``q`` and then to
    ``1 / q``, and a fractional power evaluated over a ``(T, |post|)`` block does
    not always take the same numpy code path as one over a single row -- measured,
    ``q = 1.5`` differs in the last bit. An ULP is not negligible here: the
    p-value counts how many reference statistics reach the observed one, so a
    value nudged across a tie changes a rank. At ``q == 1`` both exponents are
    the identity and equality is provable, not merely observed; ``q == 1`` is
    also augsynth's default and every call site in this library. Any other ``q``
    keeps the loop. The signed statistic takes the gather too: it is only
    offered at ``q == 1``, and a row sum over the gathered block adds the same
    values in the same order as the sum over one shifted path.
    """
    if conformal_type == "block":
        resids = np.asarray(resids, dtype=float)
        n = resids.shape[0]
        if q == 1.0:
            post = np.arange(n)[post_slice]
            shifts = resids[(post[None, :] - np.arange(n)[:, None]) % n]
            if statistic == "signed":
                return np.abs(np.sum(shifts, axis=1)) / np.sqrt(post.size)
            return np.sum(np.abs(shifts), axis=1) / np.sqrt(post.size)
        return np.array(
            [_stat(np.roll(resids, s)[post_slice], q, statistic) for s in range(n)],
            dtype=float,
        )
    if conformal_type == "iid":
        # Same ns permutations and draws as the per-permutation loop
        # ``[_stat(rng.permutation(resids)[post_slice], q) for _ in range(ns)]``,
        # but the statistic is computed once over the whole (ns, |post|) block
        # instead of ns times. ``Generator.permutation`` of an array shuffles a
        # copy with the swaps it makes on ``arange(n)``, so
        # ``rng.permutation(u)`` is ``u[rng.permutation(n)]`` element for
        # element; the permutations depend on (n, ns, seed) alone and are drawn
        # once per triple (_permutation_index). Bit-identical to the loop
        # (tests/test_conformal_permutation_cache.py).
        resids = np.asarray(resids, dtype=float)
        n = resids.shape[0]
        # Only an integer seed names a stream that later calls repeat: None asks
        # for fresh entropy, and a Generator or SeedSequence carries state.
        cacheable = (isinstance(seed, numbers.Integral) and not isinstance(seed, bool)
                     and ns * n <= _PERMUTATION_CACHE_MAX_ENTRIES)
        perm = (_permutation_index(n, ns, int(seed)) if cacheable
                else _draw_permutation_index(n, ns, seed))
        # C order, as the loop's np.empty block is: an index post block makes
        # perm[:, post] column-major, the gather keeps that layout, and the row
        # sum below then adds in another order (last bit, at q = 2 on 8 periods).
        P = np.ascontiguousarray(resids[perm[:, post_slice]])   # (ns, |post|)
        m = P.shape[1]
        if statistic == "signed":
            return np.abs(np.sum(P, axis=1)) / np.sqrt(m)
        return (np.sum(np.abs(P) ** q, axis=1) / np.sqrt(m)) ** (1.0 / q)
    raise ValueError(f"conformal_type must be 'iid' or 'block'; got {conformal_type!r}.")


def _augmented_gaps(
    y: np.ndarray,
    Y0: np.ndarray,
    Z0: Optional[np.ndarray],
    z1: Optional[np.ndarray],
    ridge_kwargs: Dict[str, Any],
    warm_start: Optional[np.ndarray] = None,
    return_base: bool = False,
    refit: str = "ridge",
):
    """Refit the control matching on the full (given) outcome window; return gaps.

    Passing the *entire* outcome path as the matching window is exactly augsynth's
    conformal refit (``X <- cbind(X, y)``): the control balances every period and
    the residuals are the treated-minus-synthetic gaps over the whole window.
    ``warm_start`` seeds the base simplex solve (e.g. the previous tau0 in a grid
    sweep); ``return_base`` also returns the base weights so the caller can chain
    the warm start. The default (no warm start, gaps only) is unchanged.

    ``refit`` picks which control is refit -- ``"ridge"`` for the augmented one
    augsynth's conformal mode is defined on (the default here, so this module's
    augsynth-facing behaviour is unchanged), ``"sc"`` for the simplex control the
    conformal procedure was published on. The rule matters for power, not just
    for fidelity; see :mod:`mlsynth.utils.conformal.refit`, which owns the
    choice so the two cannot drift apart between callers.
    """
    return conformal_refit_gaps(
        y, Y0, rule=refit, Z0=Z0, z1=z1, ridge_kwargs=ridge_kwargs,
        warm_start=warm_start, return_base=return_base,
    )


def _pre_fit_gaps(
    y: np.ndarray,
    Y0: np.ndarray,
    pre: int,
    refit: str,
    ridge_kwargs: Dict[str, Any],
) -> np.ndarray:
    """Gaps over the full window from weights fit on the pre-block alone.

    Distinct from :func:`_augmented_gaps`, which matches on every period: this
    is the ordinary point fit, used to centre a search or to report the effect,
    and it must never see the post block. Dispatches on the same rule so the
    centre and the refits around it describe the same control.
    """
    y = np.asarray(y, dtype=float)
    Y0 = np.asarray(Y0, dtype=float)
    if refit == "sc":
        from ..solvers.ridge_augment import simplex_qp

        w = simplex_qp(Y0[:pre], y[:pre])
    else:
        w = ridge_augment_weights(y[:pre], Y0[:pre], **ridge_kwargs).W
    return y - Y0 @ w


def conformal_pvalue(
    y: np.ndarray,
    Y0: np.ndarray,
    pre: int,
    *,
    lambda_: Optional[float] = None,
    Z0: Optional[np.ndarray] = None,
    z1: Optional[np.ndarray] = None,
    q: float = 1.0,
    ns: int = 1000,
    seed: Optional[int] = 0,
    conformal_type: str = "iid",
    fixed_effects: bool = False,
    finite_sample: bool = False,
    refit: str = "ridge",
    ridge_kwargs: Optional[Dict[str, Any]] = None,
    warm_start: Optional[np.ndarray] = None,
    return_base: bool = False,
    statistic: str = "sq",
    reference_start: int = 0,
):
    """Conformal p-value for the joint null of no post-treatment effect.

    Parameters
    ----------
    y : np.ndarray, shape (T,)
        Treated outcomes over all periods.
    Y0 : np.ndarray, shape (T, J)
        Donor outcomes over all periods.
    pre : int
        Number of pre-treatment periods.
    lambda_ : float, optional
        Ridge penalty to **reuse** in the refit. augsynth fixes the penalty at
        the originally CV-selected value for every conformal refit (it does not
        re-cross-validate); pass the fitted ``lambda_`` to reproduce it.

        ``None`` re-selects by CV on each refit, and that is not merely slower.
        The conformal matching window is the whole path, post block included, so
        the CV that picks the penalty is run on data containing the effect. On
        the Swedish carbon tax panel it returns 0.105 where the pre-period fit
        returns 688, and the augmentation that penalty permits absorbs the
        effect: the block-scheme p-value is 0.348 for an injected effect of 5
        and 0.348 for one of 100, against 1/T = 0.0217 with the penalty pinned.
        Only leave it ``None`` when no fitted penalty exists, and do not read the
        resulting p-value as evidence of no effect.
    Z0, z1 : np.ndarray, optional
        Auxiliary covariates (donor ``(J, K)`` / treated ``(K,)``).
    q : float
        Norm for the test statistic (augsynth default ``1``).
    ns : int
        Number of i.i.d. residual permutations (augsynth default ``1000``).
    seed : int, optional
        RNG seed for the permutations.
    warm_start : np.ndarray, optional
        Feasible simplex weights to seed the refit's base solve with, e.g. the
        previous candidate's solution in a grid sweep. A seed is a starting
        point for the solver and not a parameter of the estimand: it changes how
        many pivots the active set takes to certify, never where it certifies.
        An infeasible seed is dropped by the solver and the solve proceeds cold.
    return_base : bool, default False
        Also return the refit's base simplex weights, so a caller sweeping a
        grid can chain them. See :func:`conformal_pvalue_sweep`, which does the
        chaining.
    finite_sample : bool, default False
        Return ``(1 + #{stat >= obs}) / (1 + ns)`` instead of
        ``mean(obs <= perm)``. The plain mean is augsynth's convention and is
        kept as the default because ``geox_augsynth_geolift`` reproduces
        GeoLift, which inherits it -- but it returns exactly ``0`` when the
        observed statistic beats every permutation, and zero is not a p-value:
        ``ns`` draws cannot evidence more than ``1 / (ns + 1)``.
    fixed_effects : bool, default False
        Unit fixed effects (augsynth ``fixed_effects=TRUE``): demean every unit
        by its mean over the full matching window before the refit. Use the same
        value as the point fit. Note that this does *not* stop the refit
        absorbing a post-period level shift -- a shift of ``tau`` over ``T1`` of
        ``T`` periods survives demeaning as the same pre-to-post contrast, and
        on the Swedish carbon tax panel the p-value under the ``"ridge"`` rule
        is 0.348 at an injected effect of 100 with fixed effects on or off.
        Absorption is governed by ``refit``, not by this.
    refit : {"ridge", "sc"}, default "ridge"
        Which control the null refit uses. ``"ridge"`` is the ridge-augmented
        ASCM augsynth's conformal mode is defined on, and is the default so this
        function keeps reproducing that package. ``"sc"`` is the simplex
        synthetic control of ``scinference``'s ``estimation_method = "sc"``,
        which is what a plain SCM point estimate should be tested against: the
        augmented refit can re-level an arbitrarily large post-period effect
        away, and then the test has no power against it. See
        :mod:`mlsynth.utils.conformal.refit`.
    ridge_kwargs : dict, optional
        Other hyper-parameters forwarded to :func:`ridge_augment_weights`.
        Ignored under ``refit="sc"``.
    statistic : {"sq", "signed"}, default "sq"
        The test statistic; see the module docstring. ``"signed"`` needs
        ``q = 1``, since ``q`` is the norm of the other statistic.
    reference_start : int, default 0
        First period whose residual enters the permutation reference, at most
        ``pre - 1``. The refit still matches on every period; only the
        reference window, and with it the floor ``1 / (T - reference_start)``
        of the block p-value, moves.

    Returns
    -------
    float
        The conformal p-value ``mean(stat(observed_post) <= stat(permuted_post))``,
        or its finite-sample correction when ``finite_sample`` is set. With
        ``return_base``, the pair ``(p, base_weights)``.

    Raises
    ------
    MlsynthConfigError
        On an unknown refit rule or statistic, a ``q`` other than one with the
        signed statistic, or a ``reference_start`` outside ``[0, pre)``.
    """
    if refit not in CONFORMAL_REFIT_RULES:
        raise MlsynthConfigError(
            f"conformal refit rule must be one of {CONFORMAL_REFIT_RULES}; "
            f"got {refit!r}."
        )
    statistic = _check_statistic(statistic, q)
    reference_start = _check_reference_start(reference_start, pre)
    ridge_kwargs = dict(ridge_kwargs or {})
    if lambda_ is not None:
        ridge_kwargs["lambda_"] = lambda_
    y = np.asarray(y, dtype=float)
    Y0 = np.asarray(Y0, dtype=float)
    if fixed_effects:
        # augsynth's conformal refit (``cbind(X, y)`` then ``fixedeff``) demeans
        # every unit by its mean over the *whole* matching window -- here the
        # full path -- so the donor pool cannot absorb a post-period level shift.
        y = y - y.mean()
        Y0 = Y0 - Y0.mean(axis=0)
    if warm_start is not None:
        warm_start = np.asarray(warm_start, dtype=float).ravel()
        if warm_start.size != Y0.shape[1]:
            raise MlsynthDataError(
                f"warm_start must hold one weight per donor, shape "
                f"({Y0.shape[1]},); got shape {warm_start.shape}.")
    out = _augmented_gaps(y, Y0, Z0, z1, ridge_kwargs, warm_start=warm_start,
                          return_base=return_base, refit=refit)
    resids, base = out if return_base else (out, None)
    obs = _stat(resids[pre:], q, statistic)
    # the refit read every period; only the window from reference_start on is
    # referenced, so the post block sits at pre - reference_start inside it
    perm = _reference_stats(
        resids[reference_start:], slice(pre - reference_start, None), q,
        conformal_type=conformal_type, ns=ns, seed=seed, statistic=statistic,
    )
    if finite_sample:
        p = float((1.0 + np.sum(obs <= perm)) / (1.0 + perm.size))
    else:
        p = float(np.mean(obs <= perm))
    return (p, base) if return_base else p


def conformal_pvalue_sweep(
    y: np.ndarray,
    Y0: np.ndarray,
    pre: int,
    grid,
    **kwargs: Any,
) -> np.ndarray:
    r"""Conformal p-value at every candidate effect, chaining the refits.

    Inverting a conformal test solves the same simplex program once per
    candidate, on a design that barely moves between neighbours: only the post
    block of the treated series shifts, by one grid step. Solved cold, every
    candidate rebuilds its active set from nothing. Seeded with the previous
    candidate's solution it starts from the right support -- measured at about
    95 percent fewer pivots over a 41-point grid, and 5x to 16x less solve time
    as the donor pool grows from 20 to 60.

    The sweep walks the grid in sorted order, so consecutive solves are
    neighbouring problems, and returns p-values aligned to the caller's own
    ordering.

    Chaining changes cost and nothing else. An active set seeded from a
    neighbour certifies at the same optimum, so the p-values are identical to
    one cold call per candidate -- exactly, not nearly, which matters because a
    conformal p-value is a rank among a finite reference set and any discrepancy
    is a different rank.

    Parameters
    ----------
    y : np.ndarray, shape (T,)
        Treated outcomes over all periods, with no candidate subtracted; the
        sweep applies each candidate itself.
    Y0 : np.ndarray, shape (T, J)
        Donor outcomes over the same periods.
    pre : int
        Number of pre-treatment periods.
    grid : array-like
        Candidate constant post-period effects.
    **kwargs
        Forwarded to :func:`conformal_pvalue` (``refit``, ``conformal_type``,
        ``q``, ``ns``, ``seed``, ``lambda_``, ...).

    Returns
    -------
    np.ndarray
        One p-value per candidate, in the order ``grid`` was given.

    Raises
    ------
    MlsynthConfigError
        If ``grid`` is not a non-empty one-dimensional array of candidates.
    MlsynthDataError
        If ``grid`` holds a non-finite value.
    """
    y = np.asarray(y, dtype=float)
    Y0 = np.asarray(Y0, dtype=float)
    grid_arr = np.asarray(grid, dtype=float) if not isinstance(grid, str) else None
    if grid_arr is None or grid_arr.ndim != 1 or grid_arr.size == 0:
        raise MlsynthConfigError(
            f"grid must be a non-empty one-dimensional array of candidate "
            f"effects; got {grid!r}.")
    if not np.isfinite(grid_arr).all():
        raise MlsynthDataError("grid must be finite; it contains nan or inf.")

    kwargs.pop("warm_start", None)
    kwargs.pop("return_base", None)
    out = np.empty(grid_arr.size, dtype=float)
    base = None
    for i in np.argsort(grid_arr, kind="stable"):
        shifted = y.copy()
        shifted[pre:] -= grid_arr[i]
        out[i], base = conformal_pvalue(shifted, Y0, pre, warm_start=base,
                                        return_base=True, **kwargs)
    return out




def conformal_att_interval(
    y: np.ndarray,
    Y0: np.ndarray,
    pre: int,
    *,
    alpha: float = 0.05,
    max_span: float = 512.0,
    rtol: float = 0.02,
    max_iter: int = 32,
    **kwargs: Any,
) -> Tuple[float, float]:
    """Interval for a constant ATT, by inverting the joint test.

    ``conformal_intervals`` inverts period by period, which gives a band around
    the path; coverage of the *average* effect needs the set of constant effects
    the joint test does not reject, which is what this returns.

    The search brackets and bisects instead of scanning a grid. A fixed grid
    fails here: the non-rejected set is narrow relative to the post-window gap
    dispersion it would have to be scaled by, so a grid wide enough to be safe
    steps over the set and reports it empty. Bracketing finds each crossing to a
    relative tolerance whatever its width.

    From the point estimate, the effect is doubled outward until the test
    rejects, which brackets a crossing; that bracket is then bisected. Both
    crossings are found separately, so the interval need not be symmetric --
    the test's own asymmetry is preserved.

    The point estimate is where the search starts, not where it gives up. The
    refit reads every period, so shifting the post block by a candidate changes
    the fit as well as the residual and the most conforming candidate can sit
    well away from the estimate -- on Recast A1 seed 23 the estimate is rejected
    at ``p = 0.010`` while the test accepts a band 30% below it. When the
    estimate is rejected the search therefore relocates to the candidate that
    minimises the test statistic, found by ternary search (the statistic is
    unimodal in the candidate), and only calls the set empty if that is rejected
    too.

    Two answers are not numbers, and both are real.

    ``(nan, nan)`` is an empty confidence set: no constant effect conforms, the
    most conforming one included. A multiplicative lift on a trending panel
    produces it, because the null being inverted is a *constant* effect.

    ``-inf`` or ``+inf`` on a side is an unbounded one: the test still accepts
    ``max_span`` pre-period sigmas out, so nothing in that direction is
    excluded. Block conformal makes this reachable by construction -- its
    reference set is the ``T`` cyclic shifts, one of which is the observed path,
    so the p-value cannot fall below ``1 / T`` and at ``alpha < 1 / T`` no
    candidate is ever rejected. Returning ``max_span`` sigmas as if it were a
    bound would invent a rejection and report an interval narrower than the
    truth.
    """
    y = np.asarray(y, dtype=float)
    Y0 = np.asarray(Y0, dtype=float)
    kwargs.setdefault("conformal_type", "block")
    refit = kwargs.get("refit", "ridge")
    ridge_kwargs = {k: v for k, v in (("lambda_", kwargs.get("lambda_")),)
                    if v is not None}

    # Centre on the pre-period fit, as `conformal_intervals` does: an
    # all-period refit treats the post block as matching periods and pulls its
    # gaps toward zero, which would centre the search away from the effect. The
    # centring fit uses the same rule as the refits it centres, so the search
    # starts on the control the test is about.
    if kwargs.get("fixed_effects"):
        y_m, Y0_m = y[:pre].mean(), Y0[:pre].mean(axis=0)
        fitted = _pre_fit_gaps(y - y_m, Y0 - Y0_m, pre, refit, ridge_kwargs)
    else:
        fitted = _pre_fit_gaps(y, Y0, pre, refit, ridge_kwargs)
    centre = float(np.mean(fitted[pre:]))
    scale = float(np.std(fitted[:pre])) or abs(centre) or 1.0

    def accepts(tau0: float) -> bool:
        shifted = y.copy()
        shifted[pre:] -= tau0
        return conformal_pvalue(shifted, Y0, pre, **kwargs) > alpha

    def statistic(tau0: float) -> float:
        """The observed post-block statistic under ``H0: tau = tau0``.

        The same quantity ``conformal_pvalue`` compares against its reference
        set, without the reference set. It is continuous in the candidate where
        the p-value is a step function of granularity ``1 / T``, so it is what
        the relocation search can descend.
        """
        shifted = y.copy()
        shifted[pre:] -= tau0
        Z = Y0
        if kwargs.get("fixed_effects"):
            shifted = shifted - shifted.mean()
            Z = Z - Z.mean(axis=0)
        gaps = _augmented_gaps(shifted, Z, kwargs.get("Z0"), kwargs.get("z1"),
                               ridge_kwargs, refit=kwargs.get("refit", "ridge"))
        return _stat(gaps[pre:], kwargs.get("q", 1.0), kwargs.get("statistic", "sq"))

    def most_conforming() -> float:
        """The candidate minimising the statistic, by ternary search."""
        left, right = centre - max_span * scale, centre + max_span * scale
        for _ in range(max_iter * 2):
            if right - left <= rtol * scale:
                break
            a, b = left + (right - left) / 3.0, right - (right - left) / 3.0
            if statistic(a) <= statistic(b):
                right = b
            else:
                left = a
        return 0.5 * (left + right)

    if not accepts(centre):
        centre = most_conforming()
        if not accepts(centre):
            return float("nan"), float("nan")

    def crossing(sign: int) -> float:
        """First rejection outward from the centre, located by bisection."""
        step, far = scale, None
        while step <= max_span * scale:
            if not accepts(centre + sign * step):
                far = centre + sign * step
                break
            step *= 2.0
        if far is None:                     # nothing excluded in this direction
            return sign * float("inf")
        near = centre + sign * (step / 2.0) if step > scale else centre
        for _ in range(max_iter):
            mid = 0.5 * (near + far)
            if abs(far - near) <= rtol * scale:
                break
            if accepts(mid):
                near = mid
            else:
                far = mid
        return float(near)

    return crossing(-1), crossing(+1)


@dataclass
class ConformalIntervals:
    """Per-period conformal intervals from :func:`conformal_intervals`.

    Attributes
    ----------
    periods : list
        The post-period indices (0-based, relative to the full series).
    att : np.ndarray
        Point estimate (gap) per post period.
    lower, upper : np.ndarray
        ``1 - alpha`` confidence bounds per post period.
    p_value : np.ndarray
        Per-period p-value for a null of zero effect.
    joint_p_value : float
        The joint-null p-value (:func:`conformal_pvalue`).
    alpha : float
        Level.
    """

    periods: List[int]
    att: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    p_value: np.ndarray
    joint_p_value: float
    alpha: float


def _period_pvalue(
    y: np.ndarray,
    Y0: np.ndarray,
    pre: int,
    j: int,
    tau0: float,
    Z0: Optional[np.ndarray],
    z1: Optional[np.ndarray],
    q: float,
    ns: int,
    seed: Optional[int],
    ridge_kwargs: Dict[str, Any],
    warm_start: Optional[np.ndarray] = None,
    conformal_type: str = "iid",
    fixed_effects: bool = False,
    refit: str = "ridge",
):
    """Conformal p-value for ``H0: tau_j = tau0`` at a single post period ``j``.

    Matches on the pre-periods plus post period ``j`` (with its treated outcome
    adjusted by ``tau0``); the post-block here is the single period ``j``.
    Returns ``(p_value, base_weights)``; ``warm_start`` seeds the base solve and
    the returned base weights chain the warm start across a tau0 grid.
    """
    y = np.asarray(y, dtype=float).copy()
    Y0 = np.asarray(Y0, dtype=float)
    # matching window: pre-periods + the single post period j (adjusted by tau0)
    idx = list(range(pre)) + [j]
    y_fit = y[idx].copy()
    y_fit[-1] -= tau0
    Y0_fit = Y0[idx]
    if fixed_effects:
        # demean by the mean over this matching window (augsynth fixedeff refit)
        y_fit = y_fit - y_fit.mean()
        Y0_fit = Y0_fit - Y0_fit.mean(axis=0)
    resids, w_base = _augmented_gaps(y_fit, Y0_fit, Z0, z1, ridge_kwargs,
                                     warm_start=warm_start, return_base=True,
                                     refit=refit)
    obs = _stat(resids[-1:], q)
    perm = _reference_stats(
        resids, slice(-1, None), q, conformal_type=conformal_type, ns=ns, seed=seed
    )
    return float(np.mean(obs <= perm)), w_base


def conformal_intervals(
    y: np.ndarray,
    Y0: np.ndarray,
    pre: int,
    *,
    lambda_: Optional[float] = None,
    Z0: Optional[np.ndarray] = None,
    z1: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    q: float = 1.0,
    ns: int = 1000,
    grid_size: int = 50,
    grid: Optional[np.ndarray] = None,
    seed: Optional[int] = 0,
    conformal_type: str = "iid",
    fixed_effects: bool = False,
    refit: str = "ridge",
    finite_sample: bool = False,
    ridge_kwargs: Optional[Dict[str, Any]] = None,
) -> ConformalIntervals:
    """Per-period conformal confidence intervals by test inversion (Eq. 29).

    For each post period a grid of nulls spanning ``+/- 2`` post-RMSE around the
    point estimate is tested; the interval is the range of nulls not rejected at
    level ``alpha``. Also returns the joint-null p-value. ``lambda_`` is reused
    across refits (augsynth's behaviour; pass the fitted penalty).

    ``refit`` selects the control the null refits use, and should match the
    estimator whose effect is being tested -- ``"sc"`` for a plain simplex
    synthetic control, ``"ridge"`` (the default) for a ridge-augmented one. It
    is not a tuning knob: an augmented refit can re-level a large post-period
    effect away, and the test then has no power against it. See
    :mod:`mlsynth.utils.conformal.refit`.

    ``grid`` replaces the automatic per-period grid with one the caller supplies,
    used unchanged for every post period. The endpoints an inversion returns are
    grid points, so the grid sets the resolution of the answer; supplying one is
    what makes a comparison against another implementation value-for-value
    instead of resolution-limited (``scinference`` takes the same argument as
    ``ci_grid``). The automatic grid stays the default because it adapts its
    width to the panel's noise scale, which a fixed grid cannot.

    Which nulls survive is decided by
    :func:`~mlsynth.utils.conformal.inversion.confidence_set_bounds`; see there
    for why the rule is strict.
    """
    if refit not in CONFORMAL_REFIT_RULES:
        raise MlsynthConfigError(
            f"conformal refit rule must be one of {CONFORMAL_REFIT_RULES}; "
            f"got {refit!r}."
        )
    ridge_kwargs = dict(ridge_kwargs or {})
    if lambda_ is not None:
        ridge_kwargs["lambda_"] = lambda_
    y = np.asarray(y, dtype=float)
    Y0 = np.asarray(Y0, dtype=float)
    T = y.shape[0]
    post = list(range(pre, T))

    # Point effect from the standard pre-period ASCM fit -- the same
    # counterfactual that is plotted -- so the inversion interval is centered on
    # (and contains) it. The earlier all-period refit over-fits the post period,
    # collapsing the gaps toward zero and mis-centering the search grid. Under
    # fixed effects, demean each unit by its pre-period mean and restore the
    # level (the residual gap is invariant to the treated mean), mirroring
    # ``fit_augsynth_once(fixed_effects=True)``.
    if refit == "sc":
        from ..solvers.ridge_augment import simplex_qp

        if fixed_effects:
            y_pre_m, Y0_pre_m = y[:pre].mean(), Y0[:pre].mean(axis=0)
            w = simplex_qp(Y0[:pre] - Y0_pre_m, y[:pre] - y_pre_m)
            gap_full = (y - y_pre_m) - (Y0 - Y0_pre_m) @ w
        else:
            gap_full = y - Y0 @ simplex_qp(Y0[:pre], y[:pre])
    elif fixed_effects:
        y_pre_m = y[:pre].mean()
        Y0_pre_m = Y0[:pre].mean(axis=0)
        ra = ridge_augment_weights(y[:pre] - y_pre_m, Y0[:pre] - Y0_pre_m,
                                   Z0=Z0, z1=z1, **ridge_kwargs)
        gap_full = (y - y_pre_m) - (Y0 - Y0_pre_m) @ ra.W
    else:
        ra = ridge_augment_weights(y[:pre], Y0[:pre], Z0=Z0, z1=z1, **ridge_kwargs)
        gap_full = y - Y0 @ ra.W
    att = gap_full[pre:]
    # Grid width from the noise scale (pre-period RMSE), wide enough to bracket
    # the non-rejected region around each period's point effect.
    scale = float(np.sqrt(np.mean(gap_full[:pre] ** 2)))
    half = max(6.0 * scale, 2.0 * float(np.sqrt(np.mean(att ** 2))), 1e-9)

    user_grid = None
    if grid is not None:
        user_grid = np.asarray(grid, dtype=float).ravel()
        if user_grid.size == 0:
            raise MlsynthDataError(
                "conformal grid must hold at least one candidate effect; got an "
                "empty grid."
            )
        if not np.isfinite(user_grid).all():
            raise MlsynthDataError("conformal grid must be finite.")

    lower = np.full(len(post), np.nan)
    upper = np.full(len(post), np.nan)
    pvals = np.full(len(post), np.nan)
    for k, j in enumerate(post):
        if user_grid is None:
            tau_grid = np.linspace(att[k] - half, att[k] + half, grid_size)
        else:
            tau_grid = user_grid
        # Zero is appended so the reported per-period p-value is the p-value of
        # the no-effect null whatever the grid, which a caller-supplied grid need
        # not contain.
        tau_grid = np.append(tau_grid, 0.0)
        # Sweep the tau0 grid warm-starting each base solve from the previous
        # (nearly identical) one -- the refits collapse to ~0 pivots.
        ps = np.empty(tau_grid.size)
        w_prev = None
        for gi, tau0 in enumerate(tau_grid):
            ps[gi], w_prev = _period_pvalue(
                y, Y0, pre, j, tau0, Z0, z1, q, ns, seed, ridge_kwargs,
                warm_start=w_prev, conformal_type=conformal_type,
                fixed_effects=fixed_effects, refit=refit,
            )
        lower[k], upper[k] = confidence_set_bounds(tau_grid, ps, alpha)
        pvals[k] = float(ps[tau_grid == 0.0][0])

    joint_p = conformal_pvalue(
        y, Y0, pre, Z0=Z0, z1=z1, q=q, ns=ns, seed=seed,
        conformal_type=conformal_type, fixed_effects=fixed_effects,
        refit=refit, finite_sample=finite_sample, ridge_kwargs=ridge_kwargs,
    )
    return ConformalIntervals(
        periods=post, att=att, lower=lower, upper=upper,
        p_value=pvals, joint_p_value=joint_p, alpha=alpha,
    )
