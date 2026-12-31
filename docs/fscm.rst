Forward-Selected Synthetic Control (FSCM)
=========================================

.. currentmodule:: mlsynth

When to Use This Estimator
--------------------------

The synthetic control method (SCM) of Abadie, Diamond and Hainmueller
[ABADIE2010]_ builds a treated unit's counterfactual as a convex combination of
donor units. Conventional practice is to start from all available donors
and let the simplex weights zero out the irrelevant ones. Cerulli [FSCM]_ argues
this is often suboptimal: the number of initial donors is itself a complexity
parameter governing a bias--variance trade-off. A richer donor pool fits the
pre-treatment window better *in sample*, but each extra donor that is only
weakly correlated with the treated unit injects variance into the
counterfactual *out of sample* -- the synthetic control overfits the
pre-period and predicts the post-period worse.

``FSCM`` resolves this by treating the donor count as a tuning parameter chosen
by out-of-sample validation. It is the right tool when you have a single
treated unit and a sizeable donor pool and suspect that not all donors
deserve to be in the comparison set -- when you want SCM to tell you *how many*
and *which* donors to use. Because the
selection is greedy (forward stepwise), it scales linearly in the pool size,
unlike the :math:`2^N` exhaustive subset search.

The donor (and predictor) weights are computed by the bilevel optimization
of Malo, Eskelinen, Zhou and Kuosmanen [malo2023computing]_, implemented from
scratch in :mod:`mlsynth.utils.fscm_helpers.bilevel` -- no external QP solver
is used; the simplex programs go through the library's own exact active set. Two switches control the estimator:

* ``forward_selection`` (default ``True``) -- when ``True``, run the greedy
  forward selection with rolling-origin out-of-sample validation, fitting each
  candidate donor set with the bilevel solver. When ``False``, skip selection
  entirely and take the full bilevel solve over all donors (the global SCM
  optimum), reporting the donors that carry weight.
* ``covariates`` / ``match_periods`` -- when given, the estimator runs in
  predictor mode (Abadie's predictor matching with a bilevel-optimized
  predictor-weight matrix :math:`\mathbf{V}`); when omitted, in trajectory
  mode (matching the pre-treatment outcome path). The four combinations all
  run.

Notation
--------

Let :math:`j = 1` denote the treated unit, with all units
:math:`\mathcal{N} \coloneqq \{1, \dots, N\}` and donor pool
:math:`\mathcal{N}_0 \coloneqq \mathcal{N} \setminus \{1\}` of cardinality
:math:`N_0`. Time runs over :math:`t \in \mathcal{T} \coloneqq \{1, \dots, T\}`,
1-indexed; the intervention takes effect after period :math:`T_0`, splitting
:math:`\mathcal{T}` into the pre-period
:math:`\mathcal{T}_1 \coloneqq \{t \in \mathcal{T} : t \le T_0\}` (of length
:math:`T_0`) and the post-period
:math:`\mathcal{T}_2 \coloneqq \{t \in \mathcal{T} : t > T_0\}`.
The panel is read through :func:`mlsynth.utils.datautils.dataprep`, which
refuses with ``MlsynthDataError`` a duplicate or absent unit-period, a missing or
non-finite outcome in any period, a non-binary treatment, and a treatment that
switches off after it starts: unit 1 is treated from :math:`T_0 + 1` to the end
of the panel. FSCM then requires exactly one treated unit and
:math:`T_0 \ge 4`.

The treated series is :math:`\mathbf{y}_1` with scalar outcomes :math:`y_{1t}`,
and each donor :math:`j \in \mathcal{N}_0` contributes a series
:math:`\mathbf{y}_j`, stacked into the donor matrix
:math:`\mathbf{Y}_0 \coloneqq [\mathbf{y}_j]_{j \in \mathcal{N}_0}
\in \mathbb{R}^{T \times N_0}` (one column per donor). For a donor subset
:math:`U \subseteq \mathcal{N}_0`, the simplex weights solve

.. math::

   \mathbf{w}^\ast(U) = \operatorname*{argmin}_{\mathbf{w}\in\Delta_U}
     \sum_{t\in\mathcal{S}} \bigl(y_{1t} - \mathbf{Y}_{0,t,U}\,\mathbf{w}\bigr)^2,
   \qquad
   \Delta_U \coloneqq \Bigl\{\mathbf{w}\ge 0 : \textstyle\sum_{j\in U}w_j = 1\Bigr\},

fit over a window :math:`\mathcal{S}`, and the root-mean-square prediction error
over an evaluation window :math:`\mathcal{E}` is
:math:`\mathrm{RMSPE}_{\mathcal{E}}(U) = \sqrt{|\mathcal{E}|^{-1}\sum_{t\in\mathcal{E}}
(y_{1t} - \mathbf{Y}_{0,t,U}\mathbf{w}^\ast(U))^2}`. The synthetic counterfactual
is :math:`\widehat{\mathbf{y}}_1` with entries :math:`\widehat{y}_{1t}`, the
per-period effect is :math:`\tau_t \coloneqq y_{1t} - \widehat{y}_{1t}`, and the
ATT is :math:`\widehat{\tau} \coloneqq |\mathcal{T}_2|^{-1}
\sum_{t \in \mathcal{T}_2} \tau_t`. The significance level is :math:`\alpha`.

Computing the weights: bilevel optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With predictors, SCM jointly chooses predictor weights :math:`\mathbf{V}`
(a :math:`K\times K` non-negative diagonal matrix on the simplex) and donor
weights :math:`\mathbf{w}`. Malo et al. [malo2023computing]_ show this is an
optimistic bilevel program: the upper level fits the outcome, the lower
level fits the :math:`\mathbf{V}`-weighted predictors,

.. math::

   \min_{\mathbf{V},\mathbf{w}} \; \tfrac{1}{T_0}\bigl\|\mathbf{y}_{1,\mathcal{T}_1}
       - \mathbf{Y}_{0,\mathcal{T}_1}\mathbf{w}\bigr\|_2^2
   \quad\text{s.t.}\quad
   \mathbf{w} \in \operatorname*{argmin}_{\mathbf{w}\in\Delta}
       \bigl\|\mathbf{x}_1 - \mathbf{X}_0\mathbf{w}\bigr\|_{\mathbf{V}}^2 ,

which is NP-hard in general and is the reason off-the-shelf SCM packages can be
numerically unstable. ``mlsynth`` implements the paper's globally-convergent
iterative algorithm in three stages, short-circuiting as soon as an optimum is
certified (the paper notes the optimum is usually a corner found early):

1. Unconstrained feasibility (Section 3.1) -- solve the simplex regression
   of the treated outcome on the donors, giving the lower bound :math:`L(\mathbf{w})`
   on the upper-level loss; an LP over :math:`\mathbf{V}` checks whether some
   predictor is already matched, which certifies optimality.
2. Corner solutions (Section 3.2) -- evaluate the :math:`K` basic predictor
   weightings (all weight on one predictor) and keep the best by outcome loss.
3. Tykhonov-regularized descent (Section 3.3) -- only if a gap remains,
   descend over :math:`\mathbf{V}` for a vanishing regularization sequence.

Both the lower-level and the trajectory-mode simplex problems are solved
exactly, by the primal active-set method behind
:func:`~mlsynth.utils.weights.solve_weights`. It terminates finitely at the
minimiser and returns a Karush-Kuhn-Tucker residual with each answer, so the
weights come with a proof of optimality and donors off the support come back at
exactly zero.

A projected-gradient routine was used here previously and stops short on a wide
pool. On the full 38-donor Proposition 99 panel it lands 3.9e-2 above the
minimum pre-treatment sum of squares with weights off by 0.011, and at a
ten-period window 1.6e-1 above with weights off by 0.080. Forward selection
refits on expanding windows at every rolling origin, so that error entered
every term of the criterion the donors are ranked by. Its effect on the final
estimate is small, because selection hands the solver a two- or three-donor
pool where the routine converged to 1e-10; its effect on the cost is not, and
the exact solve runs the Proposition 99 fit about fifty times faster.

In predictor mode the optimal :math:`\mathbf{V}` is computed once on the full
donor pool and reused through forward selection.

The forward stepwise algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When ``forward_selection=True`` (default), the donor count is chosen by
Cerulli's procedure ([FSCM]_, Table 1):

1. Start from the empty model :math:`U_0 = \varnothing`.
2. For :math:`k = 0, 1, \ldots, N_0-1`: among the :math:`N_0-k` candidate donors
   not yet selected, add the one whose inclusion minimizes the in-sample
   pre-period RMSPE, giving the nested model
   :math:`U_{k+1} = U_k \cup \{j^\ast\}`.
3. For each nested model :math:`U_k`, compute an out-of-sample validation
   RMSPE and select :math:`k^\ast = \operatorname*{argmin}_k \mathrm{CV}(U_k)`.

The selected donor set is :math:`U_{k^\ast}`; ``mlsynth`` then refits the weights
on the full pre-period over :math:`U_{k^\ast}` to form the counterfactual
:math:`\widehat{y}_{1t} = \mathbf{Y}_{0,t,U_{k^\ast}}\mathbf{w}^\ast`, the gap
:math:`\tau_t = y_{1t} - \widehat{y}_{1t}`, and the ATT
:math:`\widehat{\tau} = |\mathcal{T}_2|^{-1}\sum_{t\in\mathcal{T}_2}\tau_t`.

Two properties of this procedure decide how its output should be read.

*The in-sample path cannot rise.* Step 2 adds one donor at a time and each step
minimises the same in-sample criterion, so the sequence
:math:`\mathrm{RMSPE}(U_1), \mathrm{RMSPE}(U_2), \ldots` is non-increasing.
The reason is that the :math:`k`-donor simplex is the face of the
:math:`(k+1)`-donor simplex on which the new weight is zero, so admitting a
donor can never make the best achievable fit worse. A reported path that rises
is therefore not a feature of the data; it means the weights at some step were
not the minimiser. Proposition 99 exhibited exactly that, a rise of 3.5e-05 at
steps 8 to 10, when the inner problems were solved by a projected-gradient
routine that stopped short once the fit had saturated. The path is now flat to
6.7e-16 in the saturated region, and the invariant is asserted in
``mlsynth/tests/test_fscm_scan_properties.py`` over a generated panel family.

*The validation curve compares greedy models, not best-of-size models.* Step 3
takes the argmin over :math:`\mathrm{CV}(U_k)`, and each :math:`U_k` is the set
greedy reached at size :math:`k`, which is not in general the best set of that
size. Greedy commits to its first pick and cannot undo it. On Proposition 99 the
best pair of donors scores 2.58 in-sample against the 3.98 of the pair greedy
reaches, 54 percent worse, because greedy takes Montana at :math:`k = 1` and the
best pair contains neither Montana nor Nevada together; by :math:`k = 3` greedy
has caught up and matches the exhaustive optimum exactly. So :math:`k^\ast` is
the best size along one path and not the best size overall, and a dip or kink in
the curve can reflect where greedy was on that path as much as what the data
support. On both canonical panels the set at the chosen size is the exhaustive
optimum, so nothing reported here depends on the distinction; whether it can
invert a size choice on some other panel is open, and tracked.

*The scan stops where the in-sample score stops improving.* Past that point
every remaining candidate scores identically -- 32 of 38 on Proposition 99, to
the last digit -- and each gives a unique optimum that puts exactly zero on the
donor it adds. They are one model under many labels, and which one the scan
takes is decided by the order candidates happen to be evaluated in. The
out-of-sample score does not follow, because the rolling windows are shorter
than the full pre-period and the donor is not rejected on them: on Proposition
99 the validation score moves from 2.816 to 2.893 to 2.895 over sizes 6 to 8
while the in-sample sum of squares is pinned. Since :math:`k^\ast` is the argmin
of that curve, continuing past saturation would let the tie-break choose the
donor count. The scan therefore stops, ``selection_path.saturated_at`` records
where, and a :math:`k^\ast` at the boundary raises a warning. Proposition 99
saturates after six donors and Basque after three, both well past the size each
selects.

Where the scan saturates also measures how well the inner problems are solved.
An approximate solver stops short of each optimum, and as the fit improves that
shortfall shrinks, so steps that buy nothing register as gains: the
projected-gradient routine used previously saturates after eight donors on
Proposition 99 where the exact solver saturates after six.

When ``forward_selection=False`` the selection and cross-validation are skipped:
the estimator returns the single full bilevel solve over all donors (the
global SCM optimum), reporting the weight-bearing donors. This is faster and is
the right choice when you want the canonical SCM weights, not a
parsimonious donor subset.

Rolling-origin cross-validation. Cerulli's paper splits the pre-period once
(early half train, late half test). With short pre-periods (Proposition 99 has
only 19) a single split is noisy, so ``mlsynth`` uses an expanding-window,
one-step-ahead scheme instead: for each origin :math:`t` from
:math:`\lceil T_0\cdot\texttt{cv\_split}\rceil` to :math:`T_0-1`, weights are fit
on :math:`\{1,\ldots,t-1\}` and used to forecast period :math:`t`; the
validation score is the RMSPE of those one-step forecasts. Every late
pre-period period serves as a test point, using the data more efficiently than
a single cut.

Watching and keeping the search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

FSCM solves problems inside problems. The outer problem is the donor count
:math:`k`, scored by the forecast error :math:`\mathrm{CV}(k)` and solved by
trying each count along the greedy path. Each count needs one least-squares fit
per candidate donor and one per forecast origin, and each fit takes several
steps of the active-set solver, called pivots. With predictors there is one more
problem before these, the search for the predictor weights :math:`\mathbf{V}`,
which fits donor weights once for each :math:`\mathbf{V}` it tries. The log has
a layer for each:

.. list-table::
   :header-rows: 1
   :widths: 14 14 72

   * - Layer
     - Level
     - One row per
   * - ``sizes``
     - coarse, full
     - donor count: the donor added, the pre-period and forecast errors, the
       best count so far, and the fits, pivots and seconds it took
   * - ``weightings``
     - coarse, full
     - :math:`\mathbf{V}` tried: its weights by predictor name, the pre-period
       error it leaves, the best so far, and the distance from the lowest error
       any :math:`\mathbf{V}` could give. The trials that only measure a slope
       are in the full log
   * - ``fits``
     - full
     - least-squares fit: the :math:`\mathbf{V}` or candidate donor tried, or
       the period forecast, with its error
   * - ``pivots``
     - full
     - pivot: the donors entering and leaving, the objective, and the gap, a
       bound on how far the objective is from its minimum

Two switches turn it on, each ``False`` (the default), ``"coarse"`` (or
``True``) or ``"full"``. ``verbose`` writes lines while the fit runs, through
Python's ``logging`` module. ``keep_log`` puts the rows on the result, where
``frame`` returns a layer as a table to save or plot. Neither changes an
estimate.

.. code-block:: python

   res = FSCM({"df": df, "outcome": "cigsale", "treat": "treated",
               "unitid": "state", "time": "year", "display_graphs": False,
               "verbose": "coarse", "keep_log": "full"}).fit()

   res.solve_log.frame("fits").to_csv("fits.csv", index=False)

On Proposition 99 (the data of the illustration below) the coarse lines read,
with the work columns cut::

   size   1  scored    + Montana         pre-period 4.47543  forecast 3.97045  best 1 (3.97045)
   size   2  scored    + Nevada          pre-period 3.98278  forecast 4.73028  best 1 (3.97045)
   size   3  scored    + Utah            pre-period 1.97277  forecast 1.60502  best 3 (1.60502)
   size   4  scored    + Connecticut     pre-period 1.69915  forecast 2.84526  best 3 (1.60502)
   size   5  scored    + New Hampshire   pre-period 1.65706  forecast 2.87444  best 3 (1.60502)
   size   6  scored    + Colorado        pre-period 1.6564   forecast 2.87444  best 3 (1.60502)
   size   7  saturated + -               pre-period 1.6564   forecast -        best 3 (1.60502)

``res.solve_summary`` is there with or without a log. It gives the reason the
search stopped, the runner-up count and how much worse it scored: here four
donors, behind by 1.24. The chosen count is the best of the counts tried along
the greedy path, and not of every possible donor set.

A kept or live log roughly doubles the time of a fit this small (300 fits, a
tenth of a second).

With ``match_periods`` set to 1975, 1980 and 1988 the search for
:math:`\mathbf{V}` comes first::

   weighting  bound     no V can beat this   rmspe 1.6564   best -        above bound -
   weighting  corner    y[1975]              rmspe 1.66045  best 1.66045  above bound 0.00405374
   weighting  corner    y[1980]              rmspe 1.65653  best 1.65653  above bound 0.000127456
   weighting  corner    y[1988]              rmspe 1.77358  best 1.65653  above bound 0.000127456

The first line is the best simplex fit to the outcomes, whatever the predictors
say. Each corner then puts all the weight on one predictor. Matching on 1980
alone comes within 0.0002 of the bound, so the search ends there. When the
corners leave a larger distance, lines for a descent over :math:`\mathbf{V}`
follow: its start, and each move accepted or rejected.

Assumptions (forward convex hull + selection consistency)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

FSCM relaxes canonical SCM's "the full donor pool must contain a
convex-hull match for the treated unit" to the much weaker "*some*
subset does," and the forward-stepwise selector is the device that
finds it. The four assumptions that make the selector behave:

A1 (forward convex-hull condition -- the identifying premise).
There exists a non-empty subset :math:`U^\ast \subseteq \mathcal{N}_0`
and simplex weights :math:`\mathbf{w}^\ast \in \Delta_{U^\ast}` such that the
treated unit's pre-period trajectory is (approximately) reproduced
by the corresponding donor combination,

.. math::

   y_{1t} \;\approx\; \sum_{j \in U^\ast} w_j^\ast\, y_{jt}
   \quad \text{for all } t \in \mathcal{T}_1.

*Remark.* The classical SCM hull condition is the special case
:math:`U^\ast = \mathcal{N}_0`; FSCM operates whenever some subset
(potentially a small one) supplies the hull. If no subset of
controls can form a convex hull around the target, FSCM cannot be
used -- and no amount of forward stepwise will rescue it. The
diagnostic is the lower envelope of in-sample RMSPE across the
nested models :math:`\{U_k\}`: if it never falls below the noise
floor at any size, A1 is failing.

A2 (stable pre/post relationship). The weights that reproduce
the treated unit on the pre-period also reproduce its untreated
trajectory on the post-period -- the standard SCM identification
premise carried through to the selected subset. *Remark.* This is
what licenses using pre-period out-of-sample fit (the
cross-validation test window) as a stand-in for post-period
predictive accuracy of the counterfactual, which is never
observed.

A3 (forward-stepwise selection consistency). Under regularity
conditions on the donor pool and the pre-period length (Shi &
Huang 2023, Theorem 1) [fsPDA], the forward stepwise selection rule
recovers the oracle donor set wpa1:

.. math::

   \mathbb{P}\bigl( U_{k^\ast} = U^\ast \bigr) \;\longrightarrow\; 1
   \qquad \text{as } T_0 \to \infty.

*Remark.* This is the wpa1 selection-consistency property
that distinguishes FSCM from heuristic donor pre-screening:
greedy forward steps are not just computationally tractable
(:math:`1 + N_0(N_0+1)/2` fits vs. the exhaustive :math:`2^{N_0}`), they
asymptotically pick the *right* subset. The regularity conditions
follow Shi & Huang and assume bounded donor signals, mixing
shocks within units, and a signal-strength condition on the
oracle weights (no donor in :math:`U^\ast` carries vanishing weight
in :math:`\mathbf{w}^\ast`).

A4 (informative cross-validation split). The pre-period is
long enough, and the donor / treated dynamics stable enough
across the split, that the test-RMSPE on the held-out interval
is a consistent estimate of out-of-sample prediction error.
*Remark.* mlsynth's expanding-window scheme expects the late
pre-period to resemble the post-period in distribution; if the
panel has a structural break inside the pre-window (a global
financial crisis, a regime change), this assumption fails and the
selected :math:`k^\ast` will reflect the break, not the donor pool.


Empirical Illustration: California's Proposition 99
---------------------------------------------------

Following Cerulli's application -- the canonical Abadie [ABADIE2010]_ study of
California's 1988 tobacco-control program -- ``FSCM`` runs on ``P99data.csv``
(per-capita cigarette sales, 38 control states, 1970--2000). The treated
indicator is California from 1989 onward.

.. code-block:: python

   import pandas as pd
   from mlsynth import FSCM

   url = "https://raw.githubusercontent.com/jgreathouse9/mlsynth/refs/heads/main/basedata/P99data.csv"
   df = pd.read_csv(url)
   df["treated"] = ((df["state"] == "California") & (df["year"] >= 1989)).astype(int)

   res = FSCM({"df": df, "outcome": "cigsale", "treat": "treated",
               "unitid": "state", "time": "year", "display_graphs": True}).fit()

   print(f"optimal donors : {res.n_selected} of {res.diagnostics['n_donors_available']}")
   print(f"selected       : {res.selected_donors}")
   print(f"ATT            : {res.att:.2f}")
   print(f"pre-period R^2 : {res.diagnostics['pre_r_squared']:.3f}")
   print(f"CV RMSPE       : optimum={res.diagnostics['cv_rmspe_at_optimum']:.3f}"
         f"  full pool={res.diagnostics['cv_rmspe_full_pool']:.3f}")

This prints::

   optimal donors : 3 of 38
   selected       : ['Montana', 'Nevada', 'Utah']
   ATT            : -20.15
   pre-period R^2 : 0.970
   CV RMSPE       : optimum=1.605  full pool=2.916

Forward selection keeps 3 of the 38 donors and estimates a drop of about
20 packs per capita, consistent with Abadie's original synthetic-control
estimate. The key diagnostic is the last line: the rolling-origin CV RMSPE at
the optimum (1.61) is far below using all 38 donors (2.92) -- the
out-of-sample evidence for Cerulli's bias--variance argument, that the smaller
donor set forecasts the treated unit *better* than the full pool. With
``display_graphs=True`` the second panel plots the CV-RMSPE curve against the
number of donors (the paper's Fig. 2--3), with the selected count marked.

Matching on the author's full predictor specification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``P99data.csv`` ships with Abadie's predictor specification: the covariates
``lnincome``, ``beer``, ``age15to24``, ``retprice`` and cigarette sales in
1975, 1980 and 1988. Abadie averages the covariates over 1980--1988 (beer over
1984--1988); these aggregation windows are given through ``covariate_windows``,
and the lagged smoking values through ``match_periods``. The covariates have
gaps. Each one is read through ``dataprep`` with ``missing_outcomes="keep"``,
its gaps are filled forward and then backward within each state before the
window average, and an infinite covariate value is refused with the covariate
named in the error. With
``forward_selection=False`` the estimator returns the full bilevel SCM
optimum over all donors:

.. code-block:: python

   res = FSCM({"df": df, "outcome": "cigsale", "treat": "treated",
               "unitid": "state", "time": "year", "forward_selection": False,
               "covariates": ["lnincome", "beer", "age15to24", "retprice"],
               "covariate_windows": {"lnincome": (1980, 1988), "age15to24": (1980, 1988),
                                     "retprice": (1980, 1988), "beer": (1984, 1988)},
               "match_periods": [1975, 1980, 1988]}).fit()
   print(f"R^2 {res.diagnostics['pre_r_squared']:.4f}  ATT {res.att:.2f}")
   print({str(k): round(v, 3) for k, v in res.donor_weights.items() if v > 1e-3})
   # R^2 0.9787  ATT -19.68
   # {'Utah': 0.386, 'Montana': 0.257, 'Nevada': 0.206, 'Connecticut': 0.107, 'New Hampshire': 0.043}

This reproduces the global optimum reported in Malo et al.
[malo2023computing]_ (their Table 1): :math:`R^2 = 0.979` with donor weights
concentrated on Utah, Montana, Nevada, Connecticut and New Hampshire -- the
solution the standard *Synth* package fails to reach. Consistent with the
paper's central finding, the optimal predictor weights :math:`\mathbf{V}` form a
corner solution that places all weight on a single predictor: many
predictors are interchangeable at the optimum (the upper-level loss is
non-unique in :math:`\mathbf{V}`), so the bilevel solver certifies optimality at
a corner instead of spreading weight across predictors.

.. note::

   With ``forward_selection=True`` *and* predictors, the global :math:`\mathbf{V}`
   is frozen and reused across candidate donor sets. Because that corner
   :math:`\mathbf{V}` may rest on an easily-matched predictor, it can stop
   constraining the subset fits, so the rolling-origin CV may decline to prune
   the pool. For predictor matching, ``forward_selection=False`` (the full
   bilevel optimum) is therefore the more reliable choice; forward selection is
   most useful in trajectory mode.

Verification
------------

.. note::

   Empirical (Proposition 99). In trajectory mode with forward selection,
   ``FSCM`` reproduces Cerulli's regime: a small donor set (3 of 38) with a
   rolling-origin CV RMSPE minimized below the full pool -- the
   out-of-sample signature of the bias--variance trade-off -- and an ATT
   :math:`\approx -20`. With the full Abadie predictor spec and
   ``forward_selection=False``, the bilevel solver reproduces the global SCM
   optimum of Malo et al. [malo2023computing]_ exactly (:math:`R^2 = 0.979`,
   Table 1 donor weights), which the *Synth* package does not reach.

   Solver. Every simplex solve carries a KKT residual below 1e-9, which
   settles optimality outright: the constraint set has non-empty relative
   interior, so the conditions are necessary and sufficient. Moving the
   trajectory path onto the exact solver changed the Proposition 99 ATT from
   -20.150227 to -20.151918 and left the Basque ATT unmoved, and selected the
   same donors on both; ``mlsynth/tests/test_fscm_weight_solver.py`` pins that.
   The bilevel ``unconstrained`` feasibility certificate, corner-solution
   bounds, and a determinism check are unit-tested
   (``mlsynth/tests/test_fscm_bilevel.py``). All four ``forward_selection`` x
   ``covariates`` combinations are exercised in ``mlsynth/tests/test_fscm.py``.

Core API
--------

.. automodule:: mlsynth.estimators.fscm
   :members:
   :undoc-members:
   :show-inheritance:

Configuration
-------------

.. autoclass:: mlsynth.config_models.FSCMConfig
   :members:
   :undoc-members:

Result Containers
-----------------

``FSCM.fit()`` returns a
:class:`~mlsynth.utils.fscm_helpers.structures.FSCMResults`, an
:class:`~mlsynth.config_models.EffectResult` on the standardized two-family
contract: the flat accessors ``res.att`` / ``res.counterfactual`` / ``res.gap``
/ ``res.donor_weights`` (the full-pool mapping) / ``res.pre_rmse`` resolve
through the standardized sub-models (``effects`` / ``time_series`` / ``weights``
/ ``fit_diagnostics``). The FSCM-specific detail is carried alongside: the
weight-bearing donor set (``selected_donors``), the raw simplex weight array
(``weights_vector``), the rich fit-diagnostics dict (``diagnostics`` -- pre-RMSE,
R\ :sup:`2`, donor counts, CV stats), and -- when forward selection ran --
a :class:`~mlsynth.utils.fscm_helpers.structures.FSCMSelectionPath` (per-size
in-sample and rolling-origin CV RMSPE, and the selection order;
``None`` when ``forward_selection=False``). The prepared, NumPy-only panel is
exposed as a :class:`~mlsynth.utils.fscm_helpers.structures.FSCMInputs`, with
units and time addressed through an :class:`IndexSet`.

.. note::

   The raw simplex weight array is ``res.weights_vector`` and the rich
   diagnostics dict is ``res.diagnostics``; the bare names ``res.weights`` /
   ``res.fit_diagnostics`` are reserved by the contract for the standardized
   :class:`~mlsynth.config_models.WeightsResults` /
   :class:`~mlsynth.config_models.FitDiagnosticsResults` sub-models.

.. automodule:: mlsynth.utils.fscm_helpers.structures
   :members:
   :undoc-members:
   :show-inheritance:

Helper Modules
--------------

Data preparation -- the only DataFrame touchpoint: pivots to NumPy, builds the
unit/time ``IndexSet``\es, splits pre/post, and assembles the optional covariate
arrays.

.. automodule:: mlsynth.utils.fscm_helpers.setup
   :members:
   :undoc-members:

The forward-selection / rolling-origin cross-validation engine and the
weight-fitting that dispatches to the bilevel solver (predictor mode) or the
trajectory simplex solve.

.. automodule:: mlsynth.utils.fscm_helpers.estimation
   :members:
   :undoc-members:

The log of the search: its rows, its lines, and the summary.

.. automodule:: mlsynth.utils.fscm_helpers.log
   :members:
   :undoc-members:

Plotting: the outcome paths and the donor-count CV-RMSPE selection curve.

.. automodule:: mlsynth.utils.fscm_helpers.plotter
   :members:
   :undoc-members:

Bilevel optimization (Malo et al. 2024)
---------------------------------------

A self-contained implementation of the optimistic bilevel SCM program, used as
the weight solver in predictor mode (and the simplex primitive everywhere). No
external QP solver is involved.

The simplex-constrained least-squares core: Euclidean projection onto the
probability simplex and the FISTA accelerated projected-gradient solver.

.. automodule:: mlsynth.utils.fscm_helpers.bilevel.simplex
   :members:
   :undoc-members:

The three algorithm stages -- unconstrained feasibility, corner solutions, and
Tykhonov-regularized descent.

.. automodule:: mlsynth.utils.fscm_helpers.bilevel.stages
   :members:
   :undoc-members:

The driver composing the stages, and the structured problem/solution
containers.

.. automodule:: mlsynth.utils.fscm_helpers.bilevel.solver
   :members:
   :undoc-members:

.. automodule:: mlsynth.utils.fscm_helpers.bilevel.structure
   :members:
   :undoc-members:
   :show-inheritance:
