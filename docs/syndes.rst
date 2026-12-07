Synthetic Design (SYNDES)
=========================

.. currentmodule:: mlsynth

When to Use This Estimator
--------------------------

Most synthetic-control work takes the treated unit as *given* and asks only how
to weight the donors. ``SYNDES`` answers the prior question Doudchenko et al.
[SYNDES]_ pose: when you are about to run an experiment and have
pre-treatment outcome data, *which units should you treat*? Treating units at
random -- or by hand -- leaves accuracy on the table, because the variance of
the resulting treatment-effect estimate depends on which units are treated and
how the rest are weighted into a synthetic comparison.

The authors argue this is exactly the regime of market-level experiments:
treatment can only be applied to coarse units (media markets, regions, whole
products), each unit is expensive to treat (so ``K`` is small), and
interference or equilibrium effects rule out a more granular randomization. In
that setting the experimenter both *chooses* the treated set and *estimates* the
effect, and SYNDES does both at once -- it minimizes the mean squared error of
the average-treatment-effect-on-the-treated estimator directly over the joint
choice of treatment assignment and synthetic weights. Use it when:

* you control assignment and have a panel of pre-treatment outcomes;
* you want a small, well-chosen treated set, not a random one;
* you are willing to solve a mixed-integer program for a provably optimal design
  (or to bound the achievable :ref:`power <syndes-inference>` of one).

Notation
--------

We observe an outcome :math:`y_{it}` for all units
:math:`\mathcal{N} \coloneqq \{1, \ldots, N\}` over pre-treatment periods
:math:`t \in \mathcal{T}_1 \coloneqq \{1, \ldots, T_0\}` of length
:math:`T_0 = T`. After period :math:`T_0` the experimenter assigns a binary
treatment :math:`D_i \in \{0, 1\}` to be applied over the post-treatment
periods :math:`\mathcal{T}_2 \coloneqq \{t : t > T_0\}` (of length
:math:`S - T_0`), with exactly ``K`` treated units
(:math:`\sum_i D_i = K`). The assignment vector
:math:`\mathbf{D} \coloneqq (D_1, \ldots, D_N)^\top` is itself a decision variable.
Each unit has potential outcomes :math:`(y_{it}^N, y_{it}^I)` and observed
outcome :math:`y_{it} = y_{it}(D_i)`. Synthetic weights :math:`\mathbf{w}` live
on the simplex (non-negative, summing to one on the relevant side). The estimand
is the weighted average treatment effect on the treated (wATET)
:math:`\tau \coloneqq \sum_{i:D_i=1} w_i \tau_i`, where :math:`\tau_i` is unit
:math:`i`'s additive effect.

.. note::

   Notation bridge. The single-treated-unit synthetic-control canon (treated
   :math:`j=1`, donor pool :math:`\mathcal{N}_0 \coloneqq \mathcal{N}
   \setminus \{1\}`) takes the treated unit as given, so it does not fit a
   *design* problem in which ``K`` treated units are themselves chosen. We
   therefore keep the design index :math:`i` for units, with the assignment
   vector :math:`\mathbf{D}` a decision variable, and write :math:`T_0` for the
   pre-treatment length (the page's :math:`T`) and :math:`\mathcal{T}_1` /
   :math:`\mathcal{T}_2` for the pre/post period sets.

The design problem
~~~~~~~~~~~~~~~~~~

Under the outcome model :math:`y_{it}^N = \mu_{it} + \varepsilon_{it}` with
mean-zero, homoskedastic noise (:math:`\operatorname{Var}\varepsilon_{it} =
\sigma^2`) and additive effects :math:`y_{it} = y_{it}^N + D_i \tau_i`, the
conditional MSE of the per-unit synthetic-control estimator
:math:`\widehat{\tau}_i \coloneqq y_{i,T_0+1} - \sum_{j:D_j=0} w^i_j y_{j,T_0+1}` is

.. math::

   \mathbb{E}\bigl[(\widehat{\tau}_i - \tau_i)^2 \mid \mathbf{D}, \mathbf{w}\bigr]
   = \Bigl(\mu_{i,T_0+1} - \textstyle\sum_{j:D_j=0} w^i_j \mu_{j,T_0+1}\Bigr)^2
     + \sigma^2\Bigl(1 + \textstyle\sum_{j:D_j=0} (w^i_j)^2\Bigr).

The first term is a bias from imperfect pre-treatment matching; the second a
variance that grows with the weight concentration. SYNDES minimizes the
empirical, pre-period analogue of this MSE jointly over
:math:`(\mathbf{D}, \mathbf{w})` -- the :math:`\sigma^2 \sum w^2` term becomes
the ridge penalty :math:`\lambda` below.
Because the choice of treated set makes the estimand itself stochastic, the
target is the wATET *for the units SYNDES selects*, not a fixed population ATE.

The three MIP formulations
--------------------------

The joint optimization over assignment and weights is a bilevel /
mixed-integer program and is NP-hard. Doudchenko et al. give three forms,
all exposed through ``mode`` and all solved as MIPs (auxiliary variables
linearize the weight-assignment products). They differ in *how the treated and
control sides are weighted*.

Per-unit (``mode="per_unit"``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A separate synthetic control for every treated unit:

.. math::

   \operatorname*{argmin}_{\mathbf{D}, \{w^i_j\}} \;
     \frac{1}{K T_0} \sum_{i} \sum_{t \in \mathcal{T}_1} D_i
       \Bigl(y_{it} - \textstyle\sum_j w^i_j (1 - D_j) y_{jt}\Bigr)^2
     + \frac{\lambda}{K} \sum_i \sum_j D_i (w^i_j)^2,

subject to :math:`w^i_j \ge 0`, :math:`\sum_i D_i = K`, and
:math:`\sum_j w^i_j(1 - D_j) = 1` for each treated :math:`i`. Each treated unit
draws its own simplex of control weights.

Two-way global (``mode="two_way_global"``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A single weight vector applied to both sides of one global contrast:

.. math::

   \operatorname*{argmin}_{\mathbf{D}, \{w_i\}} \;
     \frac{1}{T_0} \sum_{t \in \mathcal{T}_1} \Bigl(\textstyle\sum_i w_i D_i y_{it}
       - \sum_i w_i (1 - D_i) y_{it}\Bigr)^2 + \lambda \sum_i w_i^2,

subject to :math:`w_i \ge 0`, :math:`\sum_i D_i = K`,
:math:`\sum_i w_i D_i = 1` and :math:`\sum_i w_i (1 - D_i) = 1`. ``mlsynth``
linearizes :math:`q_i \coloneqq w_i D_i` and enforces the two normalizations with
:math:`\sum_i q_i = 1`, :math:`\sum_i w_i = 2`, so the per-period contrast is
:math:`(2\mathbf{q} - \mathbf{w})^\top \mathbf{y}_t`.

One-way global (``mode="one_way_global"``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The two-way program with the treated weights pinned equal (a simple average,
:math:`w_i = 1/K` on the treated), while the control side stays a free
synthetic control:

.. math::

   \operatorname*{argmin}_{\mathbf{D}, \mathbf{c}} \;
     \frac{1}{T_0}\sum_{t \in \mathcal{T}_1} \Bigl(\tfrac{1}{K}\textstyle\sum_i D_i y_{it}
       - \sum_i c_i y_{it}\Bigr)^2 + \lambda\Bigl(\tfrac{1}{K} + \textstyle\sum_i c_i^2\Bigr),

subject to :math:`c_i \ge 0`, :math:`\sum_i c_i = 1`, :math:`c_i \le 1 - D_i`
(treated units carry no control weight) and :math:`\sum_i D_i = K`.

.. warning::

   One-way global is not difference-in-means. Only the *treated* side is
   fixed at :math:`1/K`; the control side :math:`\mathbf{c}` is a free synthetic
   control to be optimized. Pinning *both* sides (treated :math:`1/K`, control
   :math:`1/(N-K)`) would be the randomized difference-in-means baseline, a
   different (and weaker) design.

Assumptions / Remarks.

*Assumption 1 (additive effects, homoskedastic noise).* Outcomes follow
:math:`y_{it}^N = \mu_{it} + \varepsilon_{it}` with
:math:`\mathbb{E}\varepsilon_{it}=0`, :math:`\operatorname{Var}\varepsilon_{it}
= \sigma^2`, and treatment adds :math:`\tau_i`. *Remark.* This is what makes the
MSE above decompose into the matching-bias and weight-variance terms the MIP
minimizes; :math:`\sigma^2` is unknown and is supplied through ``lam`` (default:
the pre-period sample variance).

*Assumption 2 (admissible weights).* Weights are non-negative and normalized on
their side (a convex combination), so the synthetic comparison does not
extrapolate. *Remark.* The simplex is what gives the design an interpretable
"synthetic unit" reading and bounds the variance term.

*Assumption 3 (homogeneous vs. heterogeneous effects).* When effects are
homogeneous (:math:`\tau_i \equiv \tau`) any weighted average recovers
:math:`\tau`, so the global modes can choose weights freely to minimize MSE.
When effects are heterogeneous, different weightings target different estimands;
per_unit (or the fixed-treated-weight one_way_global) keeps the estimand
well-defined. *Remark.* This is the authors' guidance for choosing a mode -- it
is about which wATET you are willing to target, not just fit.

*Assumption 4 (sharp null for inference).* The permutation test targets the
sharp null :math:`\tau_i = 0` for all treated :math:`i`. *Remark.* Correct test
size holds under the exchangeability the moving-block permutation imposes; the
authors note this requires "rather strong assumptions" in finite samples.

.. _syndes-inference:

Inference and minimum detectable effect
---------------------------------------

The test and the power curve are both functionals of a single scalar series:
the per-period contrast the design induces. Any fitted design (any mode) reduces
to a unit-level contrast vector :math:`\mathbf{c} \in \mathbb{R}^N`, and the
estimated treatment effect at period :math:`t` is its projection onto the
cross-section,

.. math::

   g_t \;\coloneqq\; \mathbf{y}_t^\top \mathbf{c}, \qquad
   \widehat{\tau} \;=\; \frac{1}{|\mathcal{T}_2|}\sum_{t \in \mathcal{T}_2} g_t .

For the two global modes :math:`\mathbf{c} = 2\mathbf{q} - \mathbf{w}` (per-unit
treated weight minus control weight); for ``per_unit`` the :math:`K` per-unit
synthetic-control estimators are averaged, giving
:math:`c_j = (D_j - \sum_i q_{ij})/K`. Because the design balances the treated
and synthetic-control sides over the pre-period, under the sharp null
:math:`\tau_i \equiv 0` the series has mean zero, :math:`\mathbb{E}[g_t]=0`, and
its pre-period fluctuations are a direct readout of the estimator's noise. Every
quantity below is computed from :math:`\{g_t\}`.

The moving-block permutation test
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``SYNDES`` tests :math:`H_0: \tau_i \equiv 0` with the moving-block permutation
test of Chernozhukov, Wuethrich and Zhu (2021). The observed statistic is the
post-period mean :math:`\widehat{\tau}`; the reference distribution is built by
cyclically shifting the stacked contrast series and recomputing the
length-:math:`|\mathcal{T}_2|` block mean at every offset. The two-sided
:math:`p`-value is the share of shifted block means at least as large in
magnitude as :math:`\widehat{\tau}`, and the test is exact under the
exchangeability the cyclic shift imposes.

Where the per-period standard error comes from
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The test compares a length-:math:`h` block mean of :math:`g_t` to its null
distribution, so the standard error that governs detectability at horizon
:math:`h \coloneqq n_{\text{post}}` is the standard deviation of that block
mean. It is estimated on the pre-period contrast
:math:`\{g_t\}_{t\in\mathcal{T}_1}` -- the only periods untouched by the
post-period effect. The i.i.d. per-period scale is the sample SD

.. math::

   \widehat{\sigma}_{\text{perm}}
     = \sqrt{\frac{1}{T_0 - 1}\sum_{t\in\mathcal{T}_1}\bigl(g_t - \bar g\bigr)^2},

reported as ``sigma_perm``. Were the :math:`g_t` serially independent, the mean
of :math:`h` of them would have standard error
:math:`\widehat{\sigma}_{\text{perm}}/\sqrt{h}` -- the textbook scaling.

Serial correlation matters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Contrast residuals are almost never independent: the weighting absorbs the level
but persistent factors (seasonality, business cycles, slow trends) leak through
-- exactly the correlation the moving-block test is exposed to. The variance of
a length-:math:`h` mean is then :math:`\sigma_{\mathrm{LR}}^2/h`, not
:math:`\sigma_{\text{perm}}^2/h`, where :math:`\sigma_{\mathrm{LR}}^2` is the
long-run variance. :func:`~mlsynth.power_analysis` estimates it with a
Newey-West (Bartlett-kernel) HAC estimator on the pre-period contrast,

.. math::

   \widehat{\sigma}_{\mathrm{LR}}^2
     = \widehat{\gamma}_0
       + 2\sum_{k=1}^{L}\Bigl(1 - \frac{k}{L+1}\Bigr)\widehat{\gamma}_k,
   \qquad
   \widehat{\gamma}_k
     = \frac{1}{T_0}\sum_{t=k+1}^{T_0}(g_t-\bar g)(g_{t-k}-\bar g),

with automatic bandwidth :math:`L = \lfloor 4\,(T_0/100)^{2/9}\rfloor`. The
Bartlett weights :math:`1 - k/(L+1)` keep the estimate non-negative, and
:math:`\widehat{\sigma}_{\mathrm{LR}}` (reported as ``long_run_sigma``)
collapses to :math:`\widehat{\sigma}_{\text{perm}}` when the contrast is white
noise. When a short horizon leaves too few overlapping blocks the estimator
falls back to the i.i.d. scaling.

The per-horizon MDE
~~~~~~~~~~~~~~~~~~~~

Collecting terms, the null standard error of the ATT estimator at horizon
:math:`h` is :math:`\mathrm{SE}(h) = \widehat{\sigma}_{\mathrm{LR}}/\sqrt{h}`,
and for a two-sided level-:math:`\alpha` test with target power
:math:`1-\beta` the minimum detectable effect -- the smallest true ATT the
design would reject :math:`H_0` for with probability :math:`1-\beta` -- is

.. math::

   \mathrm{MDE}(h) = \bigl(z_{1-\alpha/2} + z_{1-\beta}\bigr)\,
       \frac{\widehat{\sigma}_{\mathrm{LR}}}{\sqrt{h}},
   \qquad
   \mathrm{MDE}_\%(h) = 100 \times \frac{\mathrm{MDE}(h)}{\text{baseline}},

with ``baseline`` the mean pre-period outcome over the SYNDES-selected treated
units by default (alternatives: ``"overall"``, ``"control"``, or a user scalar).
This is exactly the number tabulated for horizons :math:`h = 1,\dots,12` in
``res.power_curve`` and returned by :func:`~mlsynth.power_analysis`. The power to
detect a given true effect :math:`\tau` at horizon :math:`h` uses the same SE,

.. math::

   \pi(\tau, h) = \Phi\!\Bigl(\frac{|\tau|}{\mathrm{SE}(h)} - z_{1-\alpha/2}\Bigr)
                 + \Phi\!\Bigl(-\frac{|\tau|}{\mathrm{SE}(h)} - z_{1-\alpha/2}\Bigr).

Two estimators of the same standard error
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``mlsynth`` exposes two SYNDES power surfaces. They share the contrast series
:math:`\{g_t\}` and the multiplier :math:`z_{1-\alpha/2}+z_{1-\beta}`, and
differ only in how they turn the pre-period contrast into :math:`\mathrm{SE}(h)`:

* ``res.power_curve`` and :func:`~mlsynth.power_analysis` -- the nonparametric
  Newey-West HAC above, :math:`\mathrm{SE}(h)=\widehat{\sigma}_{\mathrm{LR}}/\sqrt{h}`,
  tabulated per horizon :math:`h=1,\dots,12`.
* ``res.post_fit.power`` -- the family-wide parametric surface, which models the
  contrast as an AR(1) and uses
  :math:`\mathrm{SE}(h)=\widehat{\sigma}_{\text{placebo}}\sqrt{\mathrm{VIF}(h,\widehat{\rho})}`
  (next section).

Both collapse to the textbook
:math:`(z_{1-\alpha/2}+z_{1-\beta})\,\widehat{\sigma}/\sqrt{h}` when the contrast
is serially uncorrelated; they differ only in how the serial-correlation
correction is extrapolated (a nonparametric lag sum versus a one-parameter AR(1)
fit).

Standardized Post-Fit and Power Analysis
----------------------------------------

Every call to :meth:`SYNDES.fit` attaches a
:class:`~mlsynth.utils.post_fit.SyntheticControlPostFit` to ``res.post_fit``
— the same diagnostic surface used by LEXSCM, MAREX, and PANGEO. This is
the one-stop container downstream consumers (dashboards, paper-style reports,
comparison tables) read from, regardless of which member of the family
produced the design:

.. code-block:: python

   import numpy as np
   import pandas as pd
   from mlsynth import SYNDES

   rng = np.random.default_rng(0)
   n_units, n_periods, n_post = 8, 20, 6
   factors = rng.normal(size=(n_periods, 2))
   loadings = rng.uniform(0.3, 1.0, size=(n_units, 2))
   level = rng.uniform(8.0, 12.0, size=n_units)
   Y = level + factors @ loadings.T + rng.normal(scale=0.3, size=(n_periods, n_units))
   df = pd.DataFrame(
       [{"unit": j, "time": t, "Y": float(Y[t, j]),
         "post": int(t >= n_periods - n_post)}
        for j in range(n_units) for t in range(n_periods)]
   )
   res = SYNDES({"df": df, "outcome": "Y", "unitid": "unit", "time": "time",
                 "K": 3, "mode": "two_way_global", "post_col": "post",
                 "run_inference": True}).fit()

   pf = res.post_fit                            # SyntheticControlPostFit
   print(pf.ate, pf.ate_percent, pf.total_effect)   # treatment-effect scalars
   print(pf.rmse_fit, pf.rmse_post)                 # pre / post fit quality
   print(pf.p_value, pf.ci_lower, pf.ci_upper)      # permutation inference
   print(pf.power)                                  # PowerAnalysis (see below)

The synthetic treated / control trajectories used to populate ``post_fit`` are
the per-unit weighted aggregates ``Y[:, j] @ treated_weights`` and
``Y[:, j] @ control_weights`` over the full timeline. SYNDES has no
pre-period blank window (its inference is a moving-block permutation on the
post-period, not a placebo test on a held-out pre-tail), so
``pf.n_blank = 0`` and the power-analysis module falls back to the
pre-period gap as its placebo proxy. Mathematically the MDE surface is the
same Gaussian + AR(1) construction used across the family:

.. math::

   \mathrm{MDE}(T) = \bigl(z_{1-\alpha/2} + z_{1-\beta}\bigr) \cdot
       \widehat{\sigma}_{\text{placebo}} \cdot \sqrt{\mathrm{VIF}(T, \widehat{\rho})},

with :math:`\widehat{\sigma}_{\text{placebo}}` the per-period contrast SD on the
pre-period (the SYNDES paper's "pre-period imbalance"), :math:`\widehat{\rho}` the
lag-1 autocorrelation of that contrast clipped to :math:`(-0.99, 0.99)`, and
:math:`\mathrm{VIF}(T, \rho) = \tfrac{1}{T}\bigl(1 + 2\sum_{k=1}^{T-1}
(1-k/T)\rho^k\bigr)` the AR(1) variance-inflation factor (textbook
:math:`1/T` when :math:`\rho = 0`). See :doc:`marex` for the full derivation;
the same module powers all three estimators.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from mlsynth import SYNDES

   rng = np.random.default_rng(0)
   n_units, n_periods, n_post = 8, 20, 6
   factors = rng.normal(size=(n_periods, 2))
   loadings = rng.uniform(0.3, 1.0, size=(n_units, 2))
   level = rng.uniform(8.0, 12.0, size=n_units)
   Y = level + factors @ loadings.T + rng.normal(scale=0.3, size=(n_periods, n_units))
   df = pd.DataFrame(
       [{"unit": j, "time": t, "Y": float(Y[t, j]),
         "post": int(t >= n_periods - n_post)}
        for j in range(n_units) for t in range(n_periods)]
   )
   res = SYNDES({"df": df, "outcome": "Y", "unitid": "unit", "time": "time",
                 "K": 3, "mode": "two_way_global", "post_col": "post",
                 "run_inference": True}).fit()

   p = res.post_fit.power                        # PowerAnalysis
   print(p.headline.mde_absolute)                # MDE at the realised T_post
   print(p.headline.mde_pct)                     # ... as % of post-period baseline
   print(p.headline.power_at_observed)           # power to detect res.post_fit.ate
   print(p.curve)                                # tuple of MDEPoint per horizon

A second, per-horizon table comes back from every fit by default as
``res.power_curve`` -- a :class:`~mlsynth.SYNDESPower` over post-period horizons
``1..12``, so you can read the minimum-detectable-effect curve without a
separate :func:`~mlsynth.power_analysis` call:

.. code-block:: python

   import pandas as pd
   from mlsynth import SYNDES

   rng = __import__("numpy").random.default_rng(0)
   n_units, n_periods, n_post = 8, 20, 6
   Y = (rng.uniform(8.0, 12.0, n_units)
        + rng.normal(size=(n_periods, 2)) @ rng.uniform(0.3, 1.0, (n_units, 2)).T
        + rng.normal(scale=0.3, size=(n_periods, n_units)))
   df = pd.DataFrame(
       [{"unit": j, "time": t, "Y": float(Y[t, j]),
         "post": int(t >= n_periods - n_post)}
        for j in range(n_units) for t in range(n_periods)]
   )
   res = SYNDES({"df": df, "outcome": "Y", "unitid": "unit", "time": "time",
                 "K": 3, "mode": "two_way_global", "post_col": "post"}).fit()

   print(res.power_curve.to_dataframe())         # n_post 1..12, mde_absolute, mde_percent

Power-analysis failures (e.g. degenerate pre-period contrast) never break a
fit; ``res.post_fit.power`` and ``res.power_curve`` are simply left as ``None``
in that case. For a custom horizon grid, significance level, or baseline, call
:func:`~mlsynth.power_analysis` (per-horizon table) or
:func:`~mlsynth.utils.post_fit.compute_power_analysis` (the headline AR(1)
surface) directly.

post_col vs T0
~~~~~~~~~~~~~~

``SYNDES`` accepts either a scalar ``T0`` (count of pre-treatment periods) or
``post_col`` (a 0/1 column marking the post-treatment window). Both express
the same pre/post split — passing ``post_col`` is just the more ergonomic
form when the panel already carries an experiment-window flag. If both are
supplied and disagree, ``post_col`` wins and a ``UserWarning`` is emitted so
the override is visible. The post-treatment periods ``post_col`` marks must be
one block at the end of the panel, all pre-treatment periods first; any other
pattern raises ``MlsynthConfigError``. The panel is read through
:func:`mlsynth.utils.datautils.geoex_dataprep`, which also refuses a duplicate
or absent unit-period and a missing or non-finite outcome with
``MlsynthDataError``.

Choosing among the modes
------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Mode
     - Weighting
     - Use when
   * - ``per_unit``
     - one synthetic control per treated unit
     - effects are heterogeneous; you want unit-level estimates and the tightest per-unit fit
   * - ``two_way_global``
     - one weight vector, both sides free
     - effects are homogeneous; you want the lowest-MSE single contrast
   * - ``one_way_global``
     - treated fixed at ``1/K``, control free
     - heterogeneous effects but a simple, fixed treated average is the target estimand



How the treated group is chosen: overview
-----------------------------------------

This section is for the analyst who will run SYNDES and explain its choice. The
next one, "How the treated group is chosen: theory", gives the optimization behind
it.

SYNDES answers one question: which :math:`K` of the :math:`N` units should be
treated, so that after the experiment the treated units can be compared with the
rest? Its answer is the group for which a weighted average of the treated units
and a weighted average of the other units moved together most closely before
the experiment. If the two composites tracked each other over the pre-treatment
periods, a gap that opens between them afterwards is the treatment's effect.

In the two-way design, a treated set :math:`S` gets weights :math:`\mathbf{a}` on
its units and the control composite gets weights :math:`\mathbf{b}` on the
others, each set of weights non-negative and summing to one. The set's score is
how far apart the two composites are over the pre-period, at the best weights:

.. math::

   f(S) \;=\; \min_{\mathbf{a}, \mathbf{b}}\;
     \frac{1}{T_0} \sum_{t \in \mathcal{T}_1}
     \Bigl( \sum_{i \in S} a_i\, y_{it} - \sum_{j \notin S} b_j\, y_{jt} \Bigr)^2
     \;+\; \lambda \bigl(\lVert \mathbf{a} \rVert_2^2 + \lVert \mathbf{b} \rVert_2^2\bigr).

The first term is the average squared gap between the composites; the second, a
ridge penalty, keeps one unit from carrying all of a side's weight. SYNDES
returns the set with the smallest :math:`f(S)`. The one-way and per-unit designs
score a set differently ("The three MIP formulations" above) and are chosen the
same way.

Finding that set is two problems of very different difficulty.

- For a given :math:`S`, the best weights solve a small convex problem, the same
  kind as fitting a synthetic control, and ``mlsynth`` solves it exactly in
  microseconds. Computing :math:`f(S)` is called pricing the set.
- Choosing :math:`S` is the hard part, because there are :math:`\binom{N}{K}`
  sets to choose from: 77 million for 8 treated among 40 units, and 848 million
  for 10 among 40.

When there are at most ``candidate_limit`` sets (twenty million by default),
SYNDES prices every one, with a shortcut: a formula gives a floor under each
set's score without solving for its weights, and a set whose floor is already
above the best score found so far is skipped. Every set is either priced or
skipped on a floor that proves it cannot win, so the set returned is the best
one ("The Gram reduction" and "Solving it that way" below).

Above the limit SYNDES runs a branch and bound, which applies the same idea to
whole families of sets at once.

- A family is described by a few decisions: units that must be treated, units
  that must not be, and the rest left open. The first family leaves every unit
  open and so holds every set.
- For a family, SYNDES computes a floor under the score of every set in it. If
  the floor is already above the best set found so far, the whole family is
  discarded without pricing any of its sets: a family of three million sets
  whose floor is 0.025 cannot beat a set already priced at 0.020.
- If the floor is lower, the family is split in two, one half treating some open
  unit and the other not, and each half gets its own floor, which can only be
  higher. A family with few sets is priced set by set.

The search ends when every family has been discarded or priced, and the best
set found is then provably the best.

The floor for a family comes from a relaxation: the problem with some of its
rules loosened, so that every set in the family is still allowed and the loosened
problem's minimum can only be lower than theirs. Loosening "each unit is treated
or not" to "each unit can be partly treated" is the obvious relaxation, and it is
too loose: it sits about 80 percent below the true score ("Certifying
near-optimality" below), so it rules out little. SYNDES uses relaxations that
keep more of the problem's structure; "The two-way design above the candidate
limit" describes them.

What the result lets you say. The design SYNDES returns has the smallest
pre-period gap :math:`f(S)` among all treated groups of size :math:`K` that meet
the restrictions you set, and the search proves it. A search stopped at its work
limit (``work_limit``) returns the best group it found and a floor under every
group it did not rule out: the best possible design lies between the two, and
``certify=True`` reports both and the gap between them. The result also records
which search ran (``raw_results["search"]``: ``"price_all"`` or
``"branch_and_bound"``), how many families it bounded (``n_nodes``), and how many
of those bounds used its most expensive relaxation (``n_lifts``). Optimization
texts call that relaxation a lifted one, which is where the name comes from. It
counts computing work and has nothing to do with lift in the sense of a treatment
effect.

``backend="mip"`` reaches its design another way: it hands the whole problem to
a general mixed-integer solver (SCIP by default), which may stop at a design
within ``gap_limit`` of the best ("Solver runtime and the 5%-gap default"
below). The default, ``backend="exact"``, is the search described here.

How the treated group is chosen: theory
---------------------------------------

This section is for readers who want the optimization behind the search: the
mixed-integer program and its solver limits, the relaxations and their bounds,
and the certificate. None of it is needed to run SYNDES; "How the treated group
is chosen: overview" above is enough for that.

Solver runtime and the 5%-gap default
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The SYNDES MIP is structurally hard. The ``two_way_global`` formulation
contains a bilinear product :math:`q_i \coloneqq w_i D_i` between the
continuous weight :math:`w_i` and the binary assignment :math:`D_i`, encoded
via the standard McCormick linearisation (``q_i \le D_i``,
``q_i \le w_i``, ``q_i \ge w_i - (1 - D_i)``). McCormick is the
tightest *linear* relaxation of a bilinear term, but it is still loose
at the root LP — so the SCIP optimality gap closes slowly on long
panels even when the primal incumbent is essentially optimal. For
example on the Walmart weekly-sales panel
(:math:`N = 45,\ T_0 = 128`, :math:`K = 3`) SCIP finds the optimal
treated set within a minute, then spends an additional 30+ minutes
*proving* optimality by climbing the dual bound. The treated set
itself does not change during this proof phase.

This matters because in practice our SCM bias bounds do *not* require
optimality of the solver. `Abadie and Zhao (2026) <https://economics.mit.edu/sites/default/files/2026-02/Synthetic%20Controls%20for%20Experimental%20Design%20Feb%202026.pdf>`_ (2026, eq. 10 discussion,
p. 10 and 13), writing about their formulation, state explicitly:

   *"we do not strictly require optimality of* :math:`\{w^*, v^*\}`,
   *provided* :math:`\{w^*, v^*\}` *is feasible and*
   :math:`\bar{X} - \sum_j w^*_j X_j \approx 0` *and*
   :math:`X_j - \sum_i v^*_{ij} X_i \approx 0` *for all j such that*
   :math:`w^*_j > 0`."

Their Theorems 1 and 2 are written in terms of the residual fit, not
the QP optimality gap, so a 5%-suboptimal solution that achieves
approximate balance inherits the same econometric guarantees as a
proven-optimal one. SYNDES is not the same problem as the ones AZ are concerned with, but the conclusion still holds.

mlsynth therefore exposes two SCIP-knob fields on :class:`SYNDESConfig`
and defaults them to the production-friendly setting:

* ``gap_limit`` (default ``0.05``, i.e. 5%) -- handed to SCIP as
  ``scip_params={"limits/gap": value}``. The MIP terminates as soon
  as the primal-dual gap is within this fraction of the incumbent.
* ``time_limit`` (default ``60.0`` seconds) -- wall-clock cap on the
  solve, passed through as ``scip_params={"limits/time": value}``.
* ``certify`` (default ``False``) -- attach a *validated* optimality gap to the
  result. The lower bound is the one the mode's exact search reports on the
  whole pre-period, with the design's penalty and restrictions: for one-way and
  per-unit, the optimum itself when the search closes; for two-way, the Rayleigh
  bound over every size-:math:`K` design when the search enumerates (see "The
  Gram reduction" below), and above the candidate limit the branch and bound's
  own bound, the optimum itself when it closes. The
  certificate reports ``result.certificate.optimality_gap`` with the guarantee
  ``lower_bound`` :math:`\le` optimum :math:`\le` incumbent, and
  ``certified=True`` when the search's bound reaches its design, which a search
  that closed always shows and one stopped at its limit can. The incumbent is the returned
  design's weights scored on the whole pre-period with the design's penalty
  (``certificate.incumbent``). The search the design came from is reused when it
  ran on the whole pre-period; under holdout selection, where the design was
  fitted on the leading slice, the certificate searches the whole pre-period
  again, so the bound and the incumbent still refer to one problem. The gap is
  ``(incumbent - lower_bound) / max(|incumbent|, |lower_bound|)``. A search that
  raises gives no bound, and its note says why; a search stopped at its limit
  gives a valid bound with ``certified=False``; a bound above the incumbent
  beyond its tolerance is reported as a negative gap with ``certified=False``
  and a ``SYNDESCertificateWarning``. With ``K=None`` the two-way bound is the
  smallest over every size searched.

This certificate is an mlsynth addition, not part of Doudchenko et al. (2021):
the paper proves the design NP-hard and gives the mixed-integer program but
derives no relaxation-based lower bound. It is a design-time preprocessing step,
computed on the pre-treatment panel before any unit is treated -- off the
critical path of the experiment. It does not change the design SYNDES returns;
it only reports how far that design can be from the unattainable optimum, so you
can stop the solver early on a large panel and still know what you gave up.

With these defaults Walmart-scale designs return in under a minute, and
``design.solve_outcome.gap`` says whether the 5% gap was reached or the time
limit stopped the solve first. Tighten either knob -- or set it to ``None`` --
for research-grade optimality:

.. code-block:: python

   import numpy as np
   import pandas as pd
   from mlsynth import SYNDES

   # A small balanced panel: 8 units, 20 periods (last 6 are post-treatment).
   rng = np.random.default_rng(0)
   n_units, n_periods, n_post = 8, 20, 6
   factors = rng.normal(size=(n_periods, 2))
   loadings = rng.uniform(0.3, 1.0, size=(n_units, 2))
   level = rng.uniform(8.0, 12.0, size=n_units)
   Y = level + factors @ loadings.T + rng.normal(scale=0.3, size=(n_periods, n_units))
   df = pd.DataFrame(
       [{"unit": j, "time": t, "Y": float(Y[t, j]),
         "post": int(t >= n_periods - n_post)}
        for j in range(n_units) for t in range(n_periods)]
   )

   base = {"df": df, "outcome": "Y", "unitid": "unit", "time": "time",
           "K": 3, "mode": "two_way_global", "post_col": "post"}

   # Default: 5% gap, 60s wall-clock — production-suitable.
   SYNDES(base).fit()

   # Loosen the gap to return in seconds when you just need a
   # plausible design for prototyping.
   SYNDES({**base, "gap_limit": 0.25, "time_limit": 5.0}).fit()

   # Disable both limits for an asymptotic-optimality run. Be
   # prepared for hours-long solves on long panels.
   SYNDES({**base, "gap_limit": None, "time_limit": None}).fit()

A solve stopped by either limit returns its incumbent as the design, because
the theory needs a feasible design, not a proof of optimality. What the solve
found is recorded on the design as ``design.solve_outcome``
(:class:`~mlsynth.utils.syndes_helpers.structures.SYNDESSolveOutcome`):

- SCIP's own status (``"optimal"``, ``"gaplimit"``, ``"timelimit"``);
- whether a limit ended the solve;
- the dual bound, in the objective's units;
- the relative gap.

cvxpy reports a time-limited incumbent and a proven optimum alike as
``optimal_inaccurate``, so its status cannot tell them apart. A solve stopped
by a limit warns with ``SYNDESSolveWarning``, naming the gap.

A binding time limit can leave a design far from the optimum. On a one-way
design with 40 units and a two-second limit, SCIP's first incumbent was the last
five units. The weights are refitted for the rounded assignment, so
``objective_value`` is what the returned weights attain. Other solvers receive
neither limit, and ``solve_outcome.limits_applied`` records it.

.. note::

   If you have a commercial solver (Gurobi, CPLEX, MOSEK) installed,
   pass ``solver="GUROBI"`` and the MIP closes the gap orders of
   magnitude faster than SCIP — these solvers handle MIQP / MIQCP
   relaxations natively. The default of SCIP is chosen because it
   ships with mlsynth (via ``pyscipopt``) with no license required.

Certifying near-optimality
^^^^^^^^^^^^^^^^^^^^^^^^^^

Write the two-way program above as a quadratically constrained quadratic program
in :math:`\mathbf{x} \coloneqq (\mathbf{w}, \mathbf{q}, \mathbf{D}) \in
\mathbb{R}^{3N}`. With :math:`\mathbf{Y} \in \mathbb{R}^{T_0 \times N}` the
pre-treatment matrix and :math:`\mathbf{G} \coloneqq \mathbf{Y}^\top \mathbf{Y}`,
the per-period contrast collects into :math:`\mathbf{Y}(2\mathbf{q} - \mathbf{w})`
and

.. math::

   p^\star \;\coloneqq\; \min_{\mathbf{w}, \mathbf{q}, \mathbf{D}}\;
     \tfrac{1}{T_0}\,(2\mathbf{q} - \mathbf{w})^\top \mathbf{G}\,(2\mathbf{q} - \mathbf{w})
     \;+\; \lambda\, \mathbf{w}^\top \mathbf{w},

subject to :math:`\mathbf{1}^\top\mathbf{q} = 1`, :math:`\mathbf{1}^\top\mathbf{w} = 2`,
:math:`\mathbf{1}^\top\mathbf{D} = K`, :math:`\mathbf{q} \ge \mathbf{0}`,
:math:`\mathbf{w} \ge \mathbf{0}`, the coupling :math:`q_i = w_i D_i`, and the
integrality :math:`D_i \in \{0, 1\}`. The objective is convex in
:math:`(\mathbf{w}, \mathbf{q})`; the whole difficulty sits in the product
:math:`q_i = w_i D_i` and the integrality of :math:`\mathbf{D}`.

Continuous (McCormick) relaxation. Replace :math:`D_i \in \{0, 1\}` by
:math:`D_i \in [0, 1]` and :math:`q_i = w_i D_i` by its McCormick envelope
(:math:`q_i \le D_i`, :math:`q_i \le w_i`, :math:`q_i \ge w_i - (1 - D_i)`). The
result is one convex QP whose value :math:`p_{\mathrm{LP}}` satisfies
:math:`p_{\mathrm{LP}} \le p^\star`. For a single product :math:`q_i = w_i D_i`
with box bounds the envelope is already the exact convex hull, so nothing is lost
per coordinate -- yet :math:`p_{\mathrm{LP}}` sits far below :math:`p^\star`
(empirically ~80% low), because the envelope discards the joint second moments
the squared, coupled contrast depends on. This weak bound is precisely SCIP's
dual bound, which is why ``gap_limit`` closes so slowly.

SDP / moment relaxation (the bound ``certify`` used before the Gram reduction
below replaced it). Embed :math:`\mathbf{x}` in a moment matrix and re-introduce
the joint structure as second-moment identities:

.. math::

   \mathbf{M} \coloneqq
     \begin{bmatrix} 1 & \mathbf{x}^\top \\ \mathbf{x} & \mathbf{X} \end{bmatrix}
     \succeq 0, \qquad \mathbf{X} \;\approx\; \mathbf{x}\mathbf{x}^\top .

The objective is linear in the second moments :math:`\mathbf{X}` (it is a
quadratic form in :math:`\mathbf{x}`), and the two facts McCormick drops become
exact linear constraints on :math:`\mathbf{X}`:

.. math::

   X_{D_i, D_i} = D_i \;\;(\text{from } D_i^2 = D_i), \qquad
   X_{w_i, D_i} = q_i \;\;(\text{from } q_i = w_i D_i), \qquad
   X_{q_i, D_i} = q_i .

Minimizing the objective in the moments over :math:`\mathbf{M} \succeq 0` and the original
linear constraints is the Shor / Lasserre level-1 relaxation of the cardinality-
constrained mixed-binary QP (see [BomzeSparseQP]_ for the Shor and RLT relaxations
of exactly this sparsity-constrained quadratic family; the coordinate-wise
McCormick step is why we use the moment matrix, not a perspective reformulation, which
for indicator quadratics gives the same bound as Shor [HanPerspShor]_). Its value
:math:`p_{\mathrm{SDP}}` is sandwiched by

.. math::

   p_{\mathrm{LP}} \;\le\; p_{\mathrm{SDP}} \;\le\; p^\star \;\le\; \bar{p},

where :math:`\bar{p}` is any feasible design's objective -- in particular the
incumbent SYNDES returns. Empirically :math:`p_{\mathrm{SDP}}` recovered ~90% of
the integrality gap (within ~2--3% of :math:`p^\star`), so the gap it gave,

.. math::

   \texttt{optimality\_gap} \;\coloneqq\;
     \frac{\bar{p} - p_{\mathrm{SDP}}}{\lvert \bar{p} \rvert}
     \;\ge\; \frac{\bar{p} - p^\star}{\lvert \bar{p} \rvert}

was a valid and tight bound on how far the returned design was from optimal,
obtained without any branch-and-bound. (The relaxation was solved with a first-order
conic method, so the bound held up to solver tolerance.)

How the modes interact with the moment relaxation. In one-way global the treated weights are
pinned at :math:`1/K`, so :math:`\mathbf{D}` enters the contrast linearly: there
is no :math:`w_i D_i` product, the McCormick step is vacuous, and
:math:`p_{\mathrm{LP}} = p^\star` already (to ~1% in practice). In per-unit the
weights form an :math:`N \times N` array :math:`\{w^i_j\}`, so
:math:`\mathbf{x}` carries :math:`O(N^2)` entries and the moment matrix is
:math:`O(N^2) \times O(N^2)`, i.e. :math:`O(N^4)` -- intractable -- while the
continuous relaxation is ~70% loose. The two-way moment relaxation was :math:`O(N^3)`, and is
described here because it is what the closed-form bound below replaced. The
certificate no longer solves any relaxation: each mode's exact search reports
its own bound, and for one-way and per-unit that bound is the optimum itself
("The one-way design by search", "The per-unit design by search").

The Gram reduction
^^^^^^^^^^^^^^^^^^

The two-way certificate takes a shorter route than the moment relaxation. The reduction
behind it also explains where the design problem's difficulty sits.

Name the treated set :math:`S = \{i : D_i = 1\}`. The coupling
:math:`q_i = w_i D_i` then says only that :math:`\mathbf{q} = \mathbf{w}` on
:math:`S` and :math:`\mathbf{0}` off it, so the binary vector carries no
information the set does not. Write :math:`\mathbf{a}` for the treated weights,
:math:`\mathbf{b}` for the control weights and
:math:`\mathbf{u} \coloneqq \mathbf{a} - \mathbf{b}`. Then
:math:`2\mathbf{q} - \mathbf{w} = \mathbf{u}`, and because the two supports are
disjoint :math:`\mathbf{w}^\top\mathbf{w} = \mathbf{u}^\top\mathbf{u}`. With
:math:`\mathbf{G} \coloneqq \mathbf{Y}^\top\mathbf{Y} / T_0` the whole program
collapses, for each :math:`S`, to a convex quadratic program:

.. math::

   f(S) \;=\; \min \big\{ \mathbf{u}^\top (\mathbf{G} + \lambda \mathbf{I})\,
   \mathbf{u} \;:\; \mathbf{u}_S \ge \mathbf{0},\; \textstyle\sum_{S} u_i = 1;
   \;\; \mathbf{u}_{S^c} \le \mathbf{0},\; \textstyle\sum_{S^c} u_i = -1 \big\}.

Geometrically :math:`f(S)` is the ridge-penalized distance between the convex
hull of the treated units' pre-treatment columns and the hull of the control
units' columns. Two things follow. The panel enters only through
:math:`\mathbf{G}`, an :math:`N \times N` matrix formed once, so the length of
the pre-period stops mattering after that step. And nothing integral is left:
all of the combinatorial difficulty is the outer choice of :math:`S`.

Every feasible :math:`\mathbf{u}` has :math:`\mathbf{1}^\top\mathbf{u} = 0`, so
a level common to every unit cancels from :math:`\mathbf{Y}\mathbf{u}`, and
``mlsynth`` forms :math:`\mathbf{G}` from :math:`\mathbf{Y}` centred within each
period. That changes :math:`\mathbf{u}^\top\mathbf{G}\mathbf{u}` for no
feasible :math:`\mathbf{u}`, and leaves :math:`\mathbf{1}` in the null space of
:math:`\mathbf{G}`, a direction no design reads; ``mlsynth`` gives that direction
the mean of the other eigenvalues. Left in, a level would add an eigenvalue of
order :math:`N` times its square, and an outcome measured far from zero would look
singular to the conditioning check below. The penalty :math:`\lambda` is still
the mean within-unit variance of the uncentred panel.

Now let :math:`\boldsymbol{\sigma} \in \{-1, +1\}^N` be the indicator of
:math:`S`. The two normalizations are exactly
:math:`\mathbf{1}^\top \mathbf{u} = 0` and
:math:`\boldsymbol{\sigma}^\top \mathbf{u} = 2`, a pair of linear equalities.
Dropping the sign conditions -- which Doudchenko et al. describe as not strictly
required -- leaves a two-equality quadratic program with a closed form. Writing
:math:`\mathbf{H} \coloneqq (\mathbf{G} + \lambda\mathbf{I})^{-1}`,
:math:`\mathbf{p} \coloneqq \mathbf{H}\mathbf{1}` and
:math:`\alpha \coloneqq \mathbf{1}^\top \mathbf{H}\mathbf{1}`,

.. math::

   f(S) \;\ge\; \mathrm{lb}(S) \;=\; \frac{4\alpha}
   {\boldsymbol{\sigma}^\top \mathbf{R}\, \boldsymbol{\sigma}},
   \qquad
   \mathbf{R} \;\coloneqq\; \alpha \mathbf{H} - \mathbf{p}\mathbf{p}^\top,

with equality whenever the minimizer it returns happens to satisfy the dropped
sign conditions.

Because :math:`\mathbf{p} = \mathbf{H}\mathbf{1}` and
:math:`\mathbf{p}^\top\mathbf{1} = \alpha`, the matrix :math:`\mathbf{R}`
annihilates the constant vector: :math:`\mathbf{R}\mathbf{1} = \mathbf{0}`. Any
feasible :math:`\boldsymbol{\sigma}` splits into a piece along
:math:`\mathbf{1}`, which :math:`\mathbf{R}` kills, and an orthogonal piece of
squared norm :math:`4K(N-K)/N`. Rayleigh's inequality then caps the quadratic
form over every size-:math:`K` design at once, giving the bound ``certify``
reports:

.. math::

   p^\star \;\ge\; \frac{\alpha N}{K (N - K)\, \lambda_{\max}(\mathbf{R})}.

One matrix inverse and one eigenvalue. There is no relaxation to solve, so
there is no iteration cap to exhaust and no size gate. On the panels used to
develop it the bound reached 88.8, 90.6 and 92.0 percent of the true optimum at
:math:`K = 3, 5, 7`, against 83.2, 84.9 and 86.2 for the moment relaxation it replaced,
and took about 0.1 ms against 0.1--0.23 s. It cannot be formed in one situation:
:math:`\mathbf{G} + \lambda\mathbf{I}` is singular to working precision when
:math:`\lambda` approaches zero on a panel with fewer pre-periods than units;
"Solving it that way" below says what the search does then.

Since :math:`4\alpha` is a constant, ranking designs by :math:`\mathrm{lb}`
amounts to maximizing :math:`\boldsymbol{\sigma}^\top \mathbf{R}\,
\boldsymbol{\sigma}` over sign vectors with :math:`K` positive entries -- a
cardinality-constrained max-cut. That is where the design problem's hardness
lives once the weights are optimized away.

Solving it that way
^^^^^^^^^^^^^^^^^^^

``backend`` chooses how the design is solved. The default, ``"exact"``, searches
treated sets in every mode: two-way with the reduction above, one-way and
per-unit as described in "The one-way design by search" and "The per-unit design
by search" below. ``"mip"`` hands the mixed-integer program to ``solver``
instead.

The search scores every candidate design with one matrix product, since
:math:`\mathrm{lb}` depends on the design only through
:math:`\boldsymbol{\sigma}`. Candidates whose sign conditions turn out slack are
solved outright by that same formula, and the best of them becomes the
incumbent; any candidate whose bound already exceeds the incumbent is discarded,
because its true value can only be higher. Whatever survives goes to a projected-
gradient solve over the two simplices, which reports a Frank-Wolfe duality gap so
the answer certifies itself. On the panels used to develop it, nought or one
design out of thousands reached that last step.

What changes is the price of a candidate, not the complexity class. Choosing the
treated set is still a cardinality-constrained max-cut, and above a count of
admissible designs (``candidate_limit``, twenty million) the search stops
enumerating and branches and bounds, as "The two-way design above the candidate
limit" below describes. The projected-gradient solve's stopping rule is relative
to the problem's own scale, so the same design comes back whatever units the
outcome is measured in. What it
buys is that a candidate costs one row of a matrix product instead of a
branch-and-bound node, and that :math:`T` leaves the per-candidate cost entirely
once :math:`\mathbf{G}` is formed, so a 300-period panel costs what a 20-period
one does.

One consequence matters when comparing the two backends. ``gap_limit``
defaults to ``0.05``, so the MIP path may stop at a design 5 percent above the
optimum, and ``time_limit`` can stop it sooner. The exact backend has no such
early exit short of the branch and bound's work limit, so the two agree on the
treated set only
once the MIP is asked to prove optimality (``gap_limit=0.0``); otherwise the
search's design is the one that is at least as good.

When :math:`\mathbf{G} + \lambda\mathbf{I}` is singular to working precision,
which happens with ``lam=0`` on a panel with fewer periods than units or with a
unit that is an exact combination of others, neither the closed form nor the
branch and bound's bounds can be formed. Projected gradient needs only a positive semidefinite
matrix, so the search prices the admissible designs one by one. Since
:math:`f(S) \ge 0`, a design priced at zero, to the rounding of its terms, is
optimal and ends the search; with fewer periods than units that is the common
case. Otherwise every design is priced, the ones whose lower bound (value less
its Frank-Wolfe gap) is still under the best are priced again exactly, by an
active-set fit over the contrasts of treated and control units, as is the
design. Projected gradient's gap closes at a rate set by the conditioning of
:math:`\mathbf{G} + \lambda\mathbf{I}`, and on one panel 40,000 more iterations
left it at :math:`10^{-4}` of the value; the active-set fit stops at its optimum.
The design is certified when it is within :math:`10^{-8}` of the smallest bound
left; when it is not, ``raw_results["certified"]`` is ``False`` and a
``SYNDESSolveWarning`` names the gap. Fits there are slow, so the search
stops after 2,000 designs with none at zero, and refuses an instance past the
candidate limit outright, with an error that names
:math:`\mathrm{cond}(\mathbf{G} + \lambda\mathbf{I})` and asks for a positive
``lam`` or more pre-treatment periods. The design pool and the holdout and
information-criterion selection raise the same error. Only a restriction set
that leaves no admissible design ends the pool early.

For two-way, donor-side restrictions (``donor_exclusion``, ``donor_region_col``)
are refused: they tie the control weights to which units are treated, so a
design stops being scoreable from its treated set alone. One-way and per-unit
keep them: a donor rule shrinks a design's control pool, which their searches
price.

Every other restriction is a predicate on the treated set, and the two kinds are
handled differently. ``to_be_treated``, ``not_to_be_treated``, size eligibility
and stratum quotas are structural: they decide which candidates exist, so the
search builds candidates inside them and counts the admissible designs exactly.
That count is what the candidate limit reads, so an instance with most of its
units ineligible is enumerated on the designs it has, not on the
:math:`\binom{N}{K}` it would have had without the rules. Cluster and adjacency
conflicts and ``costs`` with a ``budget`` do not decompose over a stratum, so
they are tested on finished candidates and leave the count alone. Past the limit
the branch and bound tests them on every design it prices, and sends a unit's
conflict partners out of the treated set whenever it treats the unit.

``gap_limit``, ``time_limit``, ``solver`` describe the MIP's branch-and-bound and
are ignored by this path.

The two-way design above the candidate limit
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Past ``candidate_limit`` admissible designs (twenty million by default; forty
units with eight treated already hold 77 million), the search stops pricing every
design and runs a branch and bound. It returns the design the enumeration would
have returned, certified. "How the treated group is chosen: overview" above
introduces branch and bound in plain terms.

A node of the search fixes some units into the treated set, some out of it, and
leaves the rest free; the designs below it are the admissible ways to choose the
remaining treated units among the free ones. A node is either priced design by
design, as the enumeration prices, or bounded and split on one free unit into
a child that treats the unit and one that does not. A bound pays off only when
it rules out the node's designs at once, so the search bounds a node only when
pricing its designs would cost more than the bound, weighted by how often
bounds have ruled out nodes of that size so far.

The unit a node splits on is chosen by reliability branching (Achterberg, Koch
and Martin 2005). Each child's bound is at least its parent's, and the search
records, for each unit and each side of a split on it, the mean rise in bound
it has seen, the unit's pseudo-cost. A node splits on the unit whose two rises
score best, the score :math:`\tfrac{5}{6}\min + \tfrac{1}{6}\max` of the
two, since both children must be searched and the smaller rise decides how
much the split helps. A unit with fewer than eight rises recorded on a side has
no reliable pseudo-cost, so it is tried: both children's trust-region bounds
are computed, charged as bounds, and recorded. The search stops trying after
four trials in a row without a better score. Before any split the units are
taken in the order of the root relaxation's maximiser. On the study's nine
panels of forty units with six, eight and ten treated, the seven searches that
certify did 31% less work than splitting on the first unit in that order, and
the two stopped at the limit ended closer to their bound (0.110% from it
against 0.170% at ten treated). The rule lost on the smallest search (no
structure, six treated: 17.0 modelled seconds against 11.2). The comparison is
`benchmarks/studies/bnb_branching <https://github.com/jgreathouse9/mlsynth/tree/main/benchmarks/studies/bnb_branching>`_.

The next node is the open one whose parent had the smallest bound (best first),
so a search stopped at its limit has raised its smallest open bound as far as
its work allowed. Between equal bounds the node created last goes first, so a
split continues into the child that treats the unit; and until the search has
a design to return it goes depth first, since best first can spend its limit
near the root without reaching one. A node whose bound came from the semidefinite relaxation
passes that bound, certified, to its children. A search stopped at its limit
reports the smallest bound over the nodes it left open, each node's bound the
better of the one it inherited and its own trust-region bound. Only the
smallest is reported, so the open nodes are bounded lowest first: once the
smallest bound left is one already computed, no other node can go under it,
and the nodes not reached keep the bounds they inherited.

The bound. Every design below a node has :math:`f(S) \ge 4\alpha / U` for any
:math:`U` at least the largest :math:`\boldsymbol{\sigma}^\top \mathbf{R}\,
\boldsymbol{\sigma}` below it. With the decided units fixed, the free part
:math:`\mathbf{x} \in \{-1, +1\}^n` of :math:`\boldsymbol{\sigma}` enters as
:math:`c + 2\mathbf{b}^\top\mathbf{x} + \mathbf{x}^\top\mathbf{A}\mathbf{x}`,
with :math:`\mathbf{1}^\top\mathbf{x}` fixed by the number of units still to
treat. Two relaxations bound its maximum. The first replaces the sign vectors by
the sphere they lie on, cut by that plane: a trust-region problem solved in under
a millisecond (Moré and Sorensen 1983). The second replaces :math:`\mathbf{x}` by
the matrix :math:`\mathbf{X} = [1; \mathbf{x}][1; \mathbf{x}]^\top`, which at
every design is semidefinite with a unit diagonal and satisfies the triangle
inequalities :math:`1 \pm X_{ij} \pm X_{ik} \pm X_{jk} \ge 0`. Its bound is
computed through its dual by the procedure of the BiqCrunch solver (Krislock,
Malick and Roupin), with no interior-point solve. The search tries the
trust-region bound first, and the semidefinite one only on a node the first bound did not
rule out and whose designs cost more to price than that relaxation.

The certificate. Each bound comes with multipliers on the relaxation's constraints
(:math:`d_i` on the unit diagonal, :math:`w_k \ge 0` on the triangle
inequalities, and multipliers on :math:`\mathbf{X}` times the plane's normal),
and any multipliers give a bound: for every design below the node,

.. math::

   \boldsymbol{\sigma}^\top \mathbf{R}\, \boldsymbol{\sigma}
   \;\le\; \textstyle\sum_i d_i + \sum_k w_k + (n + 1)\,
   \lambda_{\max}(\mathbf{C}),

with :math:`\mathbf{C}` the node's matrix less the multiplied constraints, since
:math:`\mathbf{X}` is semidefinite with trace :math:`n + 1`. A node is discarded
only when this bound clears the best design found so far, computed in exact
rational arithmetic from the closed form's :math:`\alpha`, :math:`\mathbf{H}` and
:math:`\mathbf{p}`, with :math:`\lambda_{\max}` bounded above through a Cholesky
factor whose residual is computed exactly: the rigorous bound of Jansson,
Chaykin and Keil (2007), as MAREX's branch and bound certifies its own. A bound
that cannot be certified leaves its node to be split, so the floating-point
arithmetic of the relaxations decides where the search spends time, never what
it discards.

Restrictions. Forced and forbidden units start the search; stratum quotas decide
how many designs a node holds, and a node with none is dropped; a treated unit
sends its conflict partners out; and every design priced passes the cost budget
and the pool's exclusions. A bound over more designs than the admissible ones is
still a bound.

The result. ``raw_results["search"]`` is ``"branch_and_bound"``, with the nodes
bounded (``n_nodes``) and the semidefinite relaxations solved (``n_lifts``,
named in "How the treated group is chosen: overview" above), and
``raw_results["lower_bound"]`` is the search's own bound, the optimum itself
when it closes. ``work_limit`` (120 by default) caps each size's search in the
cost model's seconds: every design priced, bound, relaxation evaluation and certificate
is charged its modelled cost, so the limit stops a search whose bounds do not
prune as well as one that solves the semidefinite relaxation at every node. The costs were measured on one
thread at nodes of 10 to 60 free units: an evaluation of the relaxation's dual takes
0.5 ms at 10 free units and 1.0 ms at 40, a certificate 13 ms at 40, and a design
priced 2.5 microseconds at 40 units. On six searches at 30 to 40 units a modelled
second then took 0.89 to 1.07 seconds of the clock, so the default stops a hard
size in about two minutes. A search that reaches the limit returns its best
design and the smallest certified bound over the nodes it left open. Bounding
those nodes is charged too, against what the limit left and at most 5% of the
limit past it (6 modelled seconds at the default); a node that budget does not
reach keeps the bound it inherited, which is still a bound. The design
is certified when that bound reaches it; otherwise a ``SYNDESSolveWarning`` says
it is not a proven optimum. The costs and the limit are constants and counts,
never a clock, so the same arithmetic makes the same decisions, and stops at the
same node, on any machine. A different BLAS kernel can round a bound differently
and, through the pseudo-costs, send the search down another path: on the
benchmark panels the designs and certificates agree, and the work differs by up
to a fifth.

With ``K=None`` every size is searched, the cheapest first. A design of one size
bounds the others, so before any size is searched the swap search on
:math:`\boldsymbol{\sigma}^\top \mathbf{R}\, \boldsymbol{\sigma}` runs at every
size past the limit, and each branch and bound starts from the best design found
so far, discards every node whose bound clears it, and returns no design when
nothing at its size is better. On GeoLift's forty markets that swap search took
0.4 seconds, and every size's search but the one at the optimum's size stopped at
its root. The bound reported is the smallest over the sizes. On the four-factor
panel the search at twenty treated units, half the panel, reaches the work
limit, and after two and a half minutes the search returns a design with a bound
0.05 percent under it. Left to run without a limit, the search certifies that
design as the optimum in four minutes.

Treatment and control can trade places. The design that treats a set of units
and the design that treats every other unit fit the pre-period equally well:
the treated and control weights change places, the contrast changes sign, and
the objective is the same. So when no restriction names a side, the exact
backend keeps one design of each pair. No forced or forbidden unit, conflict
pair or budget may be set; every stratum quota must be symmetric (a quota of
``lo`` to ``hi`` treated units out of ``m`` holds for the complement as
``m - hi`` to ``m - lo``); and every excluded design must be excluded with its
complement. Then:

* with ``K=None`` the search covers the sizes from 1 to :math:`N/2` and returns
  the design with fewer treated units, the cheaper experiment to run;
* with half the units treated (:math:`K = N/2`) it searches the designs that
  treat the first unit, half of them, and the pool there excludes each design's
  complement with it.

``raw_results["mirrored"]`` records whether the rule applied. On sixteen panels
of eight units, below the candidate limit, the enumeration returned the same
designs before the rule, since it lists the designs that treat the first unit
first. Above the limit the rule halves the work:
on the four-factor panel at forty units, the search at 21 treated units, which
had not finished after 40 minutes, is the search at 19, which took 626 seconds.
A restriction that names a side turns the rule off, and every size is searched.

The study behind this search is
`benchmarks/studies/syndes_global_bnb <https://github.com/jgreathouse9/mlsynth/tree/main/benchmarks/studies/syndes_global_bnb>`_.
On forty units with ten treated, 848 million designs, the search returned the
enumeration's optimum, certified, in 55 seconds on GeoLift and 65 seconds on a
panel with no structure, where enumerating took 698 and 725 in the study. On a
panel drawn from a four-factor model the bounds prune almost nothing at that
size: certifying its optimum took about as long as enumerating every design,
and with the default ``work_limit`` the search stops after 98 seconds with the
same design, uncertified, its bound 0.17 percent under it. Below
the limit enumeration is faster: on 3.8 million designs it takes 3 seconds,
where the search took 7 to 9.

The noise stop. A design's cost is a mean over the pre-period's periods, so it
moves with the window it is measured on. Two designs whose costs differ by less
than that movement are designs the pre-period cannot tell apart, and on the slow
searches the branch and bound spends most of its nodes proving an optimum
against such designs. ``noise_stop_block=L`` (off by default) stops the search
at the pre-period's resolution, the rule PANGEO's exact search uses (see
:doc:`pangeo`).

The noise is estimated once, at the first design :math:`S_0` the solve holds
(the best of its restarts, or with ``K=None`` the best of the swap search over
every size). Its neighbours are the admissible designs one swap away, a treated
unit traded for a control, and :math:`D = f(S') - f(S_0)` is each one's cost
difference on the whole pre-period. For the closest tenth of them by
:math:`|D|` (at least one), :math:`D` is recomputed with each block of
:math:`L` consecutive periods left out, at the whole pre-period's penalty
:math:`\lambda`; the periods past the last whole block stay in every refit. With
:math:`B = \lfloor T_0 / L \rfloor` blocks, the jackknife standard error of a
difference is :math:`\big(\tfrac{B-1}{B}\sum_b (d_b - \bar d)^2\big)^{1/2}`,
and the noise is the median over those neighbours. The search then discards a
node once its bound reaches :math:`(1 - r)` times the best design found, with
:math:`r = 2\,\mathrm{noise} / f(S_0)`, so the design returned lies within
:math:`1/(1 - r)` of the optimum, and ``raw_results["lower_bound"]`` is still a
bound on it. The design counts as certified when that bound is within
:math:`r` of it, and with ``certify=True`` the certificate reports the gap
itself. ``raw_results`` carries the estimate (``noise_se``, ``noise_gap`` for
:math:`r`, ``noise_block``, ``noise_blocks`` and ``noise_neighbours``), all
``None`` when no search branched: a size small enough to enumerate is solved
exactly and pays nothing for the noise. Blocks keep a block's serial
dependence inside it; on a daily panel a block of 7 days keeps the weekly
cycle across blocks, and the pre-period needs at least two blocks.

The stop is measured in
`benchmarks/studies/design_noise <https://github.com/jgreathouse9/mlsynth/tree/main/benchmarks/studies/design_noise>`_
on eight panels of forty units with six to ten treated. On six of them the root
bound already lay within two noises of the first design, so every node the exact
search spent past the root went to designs inside the noise. Where the exact
search took 11.7 to 42.7 seconds (six of the eight), the stop took 3.2 to 8.6,
the noise estimate included, and its designs were 0 to 0.32 percent above the
exact search's. The noise
was 0.16 to 1.9 percent of the design's cost. Estimating it took 1.5 to 5.7
seconds, more than the search saves on a solve that already takes under five.

The one-way design by search
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

One-way fixes the treated weights at :math:`1/K`, so naming the treated set
:math:`S` leaves one simplex fit:

.. math::

   f(S) = \frac{\lambda}{K} + \min_{\mathbf{c} \in \Delta(P)}
   \frac{1}{T_0} \lVert \bar{\mathbf{y}}_S - \mathbf{Y}_P \mathbf{c} \rVert^2
   + \lambda \lVert \mathbf{c} \rVert^2,

where :math:`\bar{\mathbf{y}}_S` is the treated units' average and the pool
:math:`P` is the complement of :math:`S`, less every donor a ``donor_exclusion``
or ``donor_region_col`` rule removes for a unit of :math:`S`. The first term is
the penalty the fixed treated weights carry.

Written on the contrast :math:`\mathbf{u}`, which is :math:`1/K` on :math:`S` and
minus the control weights elsewhere, the fit is
:math:`\mathbf{u}^\top (\mathbf{G} + \lambda \mathbf{I}) \mathbf{u}` subject to
:math:`\mathbf{u}_S = \mathbf{1}/K`, :math:`\mathbf{1}^\top \mathbf{u} = 0` and
nonpositive entries off :math:`S`. Dropping only those sign conditions, and the
donor rules, which can only raise the value, leaves two blocks of equalities and
a closed form. With :math:`\mathbf{H} = (\mathbf{G} + \lambda \mathbf{I})^{-1}`,
:math:`\mathbf{C} = [\mathbf{E}_S, \mathbf{1}]` the treated units' coordinate
columns beside the ones vector, and :math:`\mathbf{d} = (\mathbf{1}/K, 0)`,

.. math::

   f(S) \ge \mathbf{d}^\top (\mathbf{C}^\top \mathbf{H} \mathbf{C})^{-1} \mathbf{d},

one :math:`(K + 1) \times (K + 1)` solve per set. Its constraints imply the
two-way relaxation's, so it is never below :math:`\mathrm{lb}(S)`.

The search enumerates the admissible treated sets as the two-way search does,
bounds them in blocks, and prices each block's best-bounded set as it goes, so
that later blocks keep only the sets whose bound falls below that incumbent. It
then prices the survivors in order of their bound and stops when the next bound
reaches the incumbent. Every set left unpriced has a bound at or above the
returned design, so the design is the optimum, to the rounding of the bound;
``design.solve_outcome`` reports ``status="optimal"``, the bound and a gap of
zero. The fits run on the panel centred within each period: at a level of
:math:`10^8`, fits on the uncentred panel stopped short of convergence on 222 of
3,328 sets.

When :math:`\mathbf{G} + \lambda\mathbf{I}` is singular to working precision,
which happens with ``lam=0`` on a panel with fewer periods than units or with a
unit that is an exact combination of others, no bound can be formed. Since
:math:`f(S) \ge 0`, the search then prices every admissible set, up to 10,000 of
them, and the design is still the optimum. Past that it raises, naming a positive
``lam``, more pre-treatment periods and ``backend="mip"`` as the ways out.

Above the candidate limit, the one-way design is searched by the two-way
design's branch and bound (above). One-way is two-way with the treated weights
fixed, so its value at any treated set is at least two-way's, and a node whose
two-way bound clears the best one-way design found holds no better one. The
tree, its bounds and their certificates in exact arithmetic carry over
unchanged. Only the sets a node prices differ: they are bounded by the closed
form above and fitted as the enumeration fits them, a block's best-bounded set
as it is priced and the rest in order of their bound at the end. The swap
search's local optima seed the first design. Every restriction applies, as in
the two-way search: forced and forbidden units, conflict pairs, stratum quotas,
the cost budget, the pool's excluded designs and the donor rules.

``work_limit`` caps the search in modelled seconds, as for two-way, with each
set bounded and each fit charged: about 0.4 microseconds a set at two treated
units, 3 at ten and 40 at forty, and a fit 0.8 ms on a pool of 18 controls and
2 to 3 ms on a pool of 38. A search that reaches the limit returns its best
design with ``status="work_limit"``, the smallest bound over the nodes and sets
it left open, and a ``SYNDESSolveWarning``.

On the study's 24 instances past the limit, at the default limit on one
thread, the search certified the optimum on 7: GeoLift with ten treated in 52
seconds, the structureless panels at 40 units in 42 to 97 seconds, and the
four-factor panels at 100 units with five treated in 143 seconds. On the other
17 it stopped at the limit with its design 0.06 to 1.2 percent above its bound
(median 0.45 percent); at 100 units with ten treated that bound is the Rayleigh
bound. Its design matched the swap search's on 16 instances and improved on it
on 8, by up to 0.8 percent. Against SCIP at the MIP path's defaults it was
better on 19, equal on 3, and worse on 2, by 0.09 and 0.15 percent.
With one unit forced into the treated set, two forbidden and two conflict pairs
on every instance, the search certified 10 of the 24, in 4 to 98 seconds, and
stopped at the limit on the other 14 with its design 0.03 to 1.3 percent above
its bound (median 0.55 percent). Every design kept the restrictions, which the
swap search refused past the limit.

The study behind this search is
`benchmarks/studies/syndes_one_way_exact <https://github.com/jgreathouse9/mlsynth/tree/main/benchmarks/studies/syndes_one_way_exact>`_.
The ridge bound equalled the optimum to rounding on 126 of 132 enumerable runs
and was within 0.2 percent on the other 6, so the search priced one set on all
but one run, and its cost was the enumeration, about 10 microseconds a set in
that study. Both searches now build their candidates as arrays and score them
in blocks of 20,000, which brought the enumeration to about 1 microsecond a set
at 40 units (two-way 0.8, one-way 1.1). SCIP
at the MIP path's defaults returned a design on every run, the optimum on 35 of
54, and one up to 10 percent worse on the rest.

The per-unit design by search
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Per-unit has the same structure. Doudchenko et al. (2021, Appendix A.3) observe
that it is :math:`K` one-way problems, one per treated unit, each with every
control unit as a donor. Once the treated set :math:`S` is named, no binary is
left:

.. math::

   f(S) = \frac{1}{K} \sum_{i \in S} \phi_i(S^c), \qquad
   \phi_i(P) = \min_{\mathbf{v} \in \Delta(P)}
   \frac{1}{T_0} \lVert \mathbf{y}_i - \mathbf{Y}_P \mathbf{v} \rVert^2
   + \lambda \lVert \mathbf{v} \rVert^2,

where :math:`\Delta(P)` is the simplex over the pool :math:`P`, which also lacks
the donors a ``donor_exclusion`` or ``donor_region_col`` rule removes for unit
:math:`i`. A unit's fit can only get worse as its pool shrinks, and that gives a
bound for a branch and bound on units. A node fixes a set :math:`F` of treated
units and a set of controls. Every completion of it contains :math:`F`, so every
pool in it lacks :math:`F`, and

.. math::

   f(S) \ge \frac{1}{K} \Big[ \sum_{i \in F} \phi_i(N \setminus F)
   + \text{the } K - |F| \text{ smallest } \phi_u\big(N \setminus (F \cup \{u\})\big)
   \Big]

over the undecided units :math:`u`. The bound tightens as :math:`F` grows and
equals :math:`f(S)` at a leaf. When the search closes, every node it discarded
had a bound at or above the returned design, so the design is the optimum;
``design.solve_outcome`` reports ``status="optimal"``, the lower bound and a gap
of zero. The search counts its work in modelled seconds, as the two-way search
does: each fit is charged by the size of its matrix and each node by the
panel's units, constants fitted to the 540,262 fits of the per-unit study's
panels. It stops at ``work_limit`` (120 by default), read between nodes. A
search that reaches it returns its best design with
``status="work_limit"``, the smallest bound it left open, the gap to it, and a
``SYNDESSolveWarning``; ``raw_results["work"]`` is the work done.

``noise_stop_block=L`` stops this search at the pre-period's resolution, by the
two-way search's rule (the noise stop in "The two-way design above the
candidate limit"). The search runs exact for one modelled second, then
estimates the noise once, at the design it holds (or at the first it finds
after); a search that closes sooner is exact and pays nothing for the
estimate. The design the search starts from, the forced units and the units
with the best root fits, is a poor place to estimate it: on the panels below it
was 0.06 to 6.1 percent above the optimum, inside the stop's gap on every one,
and a stop estimated there returned it. A neighbour's cost is the per-unit cost, with
each treated unit's donor exclusions applied on the whole pre-period and in
every refit, and a neighbour that leaves a treated unit without a donor has no
cost and is left out. A node then goes once its bound reaches :math:`(1 - r)`
times the incumbent. Every node discarded had a bound at or above
:math:`(1 - r)` times the design returned, so that design lies within
:math:`1/(1 - r)` of the optimum, and the smallest bound discarded under the
incumbent enters ``lower_bound``, which stays a bound on it. A search that
closes reports ``status="optimal"`` with the gap to that bound, at most
:math:`r`, and ``raw_results`` carries the same noise fields as two-way.

The stop is measured on the per-unit panels of
`benchmarks/studies/design_noise <https://github.com/jgreathouse9/mlsynth/tree/main/benchmarks/studies/design_noise>`_:
GeoLift's 40 markets with ten treated and blocks of seven days, and six panels
of 20 or 40 units around a common shock with ten treated. Where the exact search
took 9.3 to 36.0 seconds (four of the seven), the stop took 3.3 to 7.7, the
noise estimate included, and its designs were 0 to 0.19 percent above the
optimum. On the 40-unit panels the exact search took 0.8 to 5.2 seconds and the
stop 3.7 to 4.7, nearly all of it the estimate, which prices each of the 300
one-swap neighbours. The noise was 1.0 to 3.9 percent of the design's cost.

Each fit is a simplex least-squares problem, solved by the active-set solver
with its convergence checked, on the panel centred within each period and
divided by its root mean square. Both changes leave every fit's optimum where
it was, since a unit's residual is a simplex combination, and they keep the
solver's tolerances at a fixed scale: on a panel measured in units of
:math:`10^{-5}` the uncentred fits gave a design 1 percent worse than the
optimum.

The study behind this search is
`benchmarks/studies/syndes_per_unit_exact <https://github.com/jgreathouse9/mlsynth/tree/main/benchmarks/studies/syndes_per_unit_exact>`_.
On 156 runs it closed every one, in at most 28 seconds, with half of twenty
units treated on a panel with no structure as the hardest case. The library's
search, with its convergence checks and recorded gaps, takes 72 to 75 seconds on
that case, 74 modelled, inside its default limit. SCIP at the
MIP path's defaults (60 seconds, a 5 percent gap) returned the optimum on 14 of
78 runs; from 40 units its time limit bound on nearly every run, and its design
was a median 56 percent worse where it was not optimal.

Multiple Treatment Arms
-----------------------

When a single experiment runs several treatment arms (e.g. different
creatives, offers, or price points, each rolled out to its own set of
markets), pass an ``arm`` column. ``SYNDES`` then solves the design problem
independently within each arm's units and returns a
:class:`~mlsynth.utils.syndes_helpers.structures.SYNDESMultiArmResults` —
a dict of per-arm results keyed by arm label. Every option (``mode``, ``K``,
``lam``, inference) applies within each arm, and ``K`` is interpreted
per arm (so it must be smaller than the smallest arm's unit count).

.. code-block:: python

   import numpy as np
   import pandas as pd
   from mlsynth import SYNDES

   # Two arms (A, B), each with 6 markets over 20 periods (last 6 post).
   rng = np.random.default_rng(0)
   n_per_arm, n_periods, n_post = 6, 20, 6
   rows = []
   for arm in ("A", "B"):
       factors = rng.normal(size=(n_periods, 2))
       for j in range(n_per_arm):
           loading = rng.uniform(0.3, 1.0, size=2)
           level = rng.uniform(8.0, 12.0)
           series = level + factors @ loading + rng.normal(scale=0.3, size=n_periods)
           for t in range(n_periods):
               rows.append({"DMA": f"{arm}{j}", "week": t, "sales": float(series[t]),
                            "treat": arm, "post": int(t >= n_periods - n_post)})
   df = pd.DataFrame(rows)

   res = SYNDES({
       "df": df, "outcome": "sales", "unitid": "DMA", "time": "week",
       "arm": "treat",                 # categorical arm label per unit
       "K": 3, "mode": "two_way_global", "post_col": "post",
       "run_inference": True,
   }).fit()

   print(res.arm_designs["A"])              # full SYNDESResults for arm A
   print(res.atet_by_arm())                 # {arm: ATET}
   print(res.selected_unit_labels_by_arm()) # {arm: treated units}

The arm column must be constant within each unit over time. ``arm`` is not
compatible with the global ``costs``/``budget`` constraint (the cost vector is
defined over all units, not per arm). When ``arm`` is ``None`` (default), a
single :class:`SYNDESResults` is returned, exactly as before.

Across groups: arm vs. quotas vs. restrictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Three mechanisms touch on grouping/geography; they are distinct, not
interchangeable. Pick by what you actually want:

* A *separate experiment per group* -- its own estimand, its own donor pool:
  ``arm`` (above). This is the SYNDES analog of MAREX's ``cluster``
  (:doc:`marex`), which bakes the same idea into a per-cluster objective.
  ``arm`` partitions the units and solves an independent design in each.
* *One* design representative of *every* group (coverage): ``stratum_col`` with
  ``min_per_stratum`` / ``max_per_stratum`` -- one shared donor pool, one
  estimand, with a quota of treated units per group.
* *One* design with geographic / forcing limits: the restriction suite (force
  in/out, border conflict, size band, donor rules).

A constraint cannot split one design into ``K`` independent designs, so ``arm``
is not a special case of the quota -- it is a different object (``K`` estimands
and ``K`` disjoint donor pools). The asymmetry with MAREX: there the
restrictions compose *with* ``cluster`` (they apply within each cluster), because
``cluster`` lives in the objective; in SYNDES ``arm`` runs separate solves and
does **not** combine with the restriction fields -- to get both, loop a
restricted ``SYNDES`` over each arm's sub-panel.

Example
-------

``SYNDES`` takes a long balanced panel and a pre/post split (``post_col`` or
``T0``). The example below is self-contained -- it generates a small panel and
runs end to end (``pyscipopt`` ships with ``mlsynth``, so the ``SCIP`` solver is
available on install). The same call shape serves all three designs.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from mlsynth import SYNDES, power_analysis

   # A small balanced panel: 8 units, 20 periods (last 6 are post-treatment).
   rng = np.random.default_rng(0)
   n_units, n_periods, n_post = 8, 20, 6
   factors = rng.normal(size=(n_periods, 2))
   loadings = rng.uniform(0.3, 1.0, size=(n_units, 2))
   level = rng.uniform(8.0, 12.0, size=n_units)          # positive unit baselines
   Y = level + factors @ loadings.T + rng.normal(scale=0.3, size=(n_periods, n_units))
   df = pd.DataFrame(
       [{"unit": j, "time": t, "Y": float(Y[t, j]),
         "post": int(t >= n_periods - n_post)}
        for j in range(n_units) for t in range(n_periods)]
   )

   res = SYNDES({
       "df": df, "outcome": "Y", "unitid": "unit", "time": "time",
       "K": 3, "mode": "two_way_global", "post_col": "post",
       "run_inference": True, "alpha": 0.05, "solver": "SCIP",
   }).fit()

   print(res.design.selected_unit_labels)   # which units to treat
   print(res.design.control_weights)        # synthetic-control weights
   print(res.design.pre_fit_rmse)           # pre-period balance of the design
   print(res.inference.atet, res.inference.p_value)

   mde = power_analysis(res, n_post_periods=[4, 8, 12], power=0.80)
   print(mde.to_dataframe())                # minimum detectable effect by horizon

A budget constraint (``costs`` + ``budget``) adds
:math:`\sum_i \mathrm{cost}_i D_i \le B` to the MIP; ``mode="two_way_global"``
also accepts ``K=None`` to let the program choose the number of treated units.

Design restrictions (geography, clustering, size, forcing)
----------------------------------------------------------

Because SYNDES selects the treated set by a MIP over a binary assignment vector
:math:`D`, the geographic and clustering restrictions LEXSCM and MAREX expose
become linear constraints on :math:`D` -- the same vocabulary, enforced
exactly, not by filtering enumerated candidates:

* ``to_be_treated`` -- units forced into the treated set
  (:math:`D_i = 1`); ``not_to_be_treated`` -- units forbidden from treatment
  (:math:`D_i = 0`), which stay available as control donors.
* ``cluster_col`` and/or ``adjacency`` with ``spillover_threshold`` -- a
  spillover/interference conflict graph (built by the same helper LEXSCM uses).
  Two units that share a cluster, or whose adjacency entry exceeds the
  threshold, may not both be treated (:math:`D_i + D_j \le 1`), so the design
  never places treated units where they would interfere.
* ``stratum_col`` with ``min_per_stratum`` / ``max_per_stratum`` -- coverage
  quotas: at least ``min_per_stratum`` treated units in every stratum that
  contains a treatable unit, and at most ``max_per_stratum`` in any stratum
  (:math:`\min \le \sum_{i \in s} D_i \le \max`).
* ``size_col`` with ``min_size`` / ``max_size`` -- a treated-unit size band;
  units outside it lose treatment eligibility (:math:`D_i = 0`) but remain
  donors.

The ``cluster_col`` / ``stratum_col`` / ``size_col`` columns must be constant
within each unit. Restrictions compose with each other and with ``costs`` /
``budget``, and they flow through every selection rule (in-sample, ``holdout``,
``ic``). They are not available with an ``arm`` column (restrictions are global,
not per-arm), and donor-side rules are unavailable under ``two_way_global``
(they tie the control weights to the assignment; use ``one_way_global`` or
``per_unit``). Infeasible
combinations -- forcing more units than ``K``, or forbidding so many that fewer
than ``K`` remain treatable -- raise a translated ``MlsynthConfigError``
instead of leaking a solver ``INFEASIBLE``.

.. code-block:: python

   import pandas as pd
   from mlsynth import SYNDES

   res = SYNDES({
       "df": df, "outcome": "Y", "unitid": "location", "time": "date",
       "K": 3, "mode": "two_way_global", "post_col": "post",
       "to_be_treated": ["chicago"],          # force this market in
       "cluster_col": "dma",                  # no two treated in one DMA
       "stratum_col": "region",               # ...
       "min_per_stratum": 1,                  # at least one treated per region
       "size_col": "population",              # only mid-sized markets treatable
       "min_size": 5e5, "max_size": 5e6,
   }).fit()

   print(sorted(res.design.selected_unit_labels.tolist()))

Restricting the donor pool (region-matched, non-bordering)
----------------------------------------------------------

The restrictions above constrain *who is treated*. A separate family constrains
*who may be a treated unit's donor* -- the control side. The primitive is a
donor-exclusion relation :math:`B_{ij}` ("if :math:`i` is treated, :math:`j` may
not be its donor"), enforced by coupling the assignment :math:`D` to the mode's
control weights, so it works in every mode:

.. math::

   \text{one-way global:}\quad & c_j \le 1 - D_i, \\
   \text{two-way global:}\quad & w_j - q_j \le 1 - D_i, \\
   \text{per-unit:}\quad       & w_{ij} = 0.

Two convenience knobs (and one escape hatch) fill :math:`B`:

* ``donor_region_col`` -- a donor must share the treated unit's value in this
  column (e.g. a Census region). So a Midwest market can borrow from another
  Midwest market but never from a Northeast one.
* ``exclude_bordering_donors`` -- a treated unit's spillover neighbours (from
  ``cluster_col`` / ``adjacency`` + ``spillover_threshold``) are dropped from its
  donor pool, so a donor cannot sit right across the treated unit's border (the
  Vives-i-Bastida exclusion restriction). Requires a conflict source.
* ``donor_exclusion`` -- an explicit per-pair matrix (DataFrame keyed by unit
  label, entry :math:`[i, j] > 0` forbids :math:`j` as a donor for :math:`i`),
  combined with the above by union. The fully general form.

A subtlety: the global modes share *one* donor vector across all
treated units, so ``donor_region_col`` there forces the treated set into a
single region (one donor vector cannot be same-region as treated units from two
regions). The ``per_unit`` mode gives each treated unit its own synthetic
control, so it supports a genuinely multi-region design -- Detroit drawing from
the Midwest and a Pennsylvania market drawing from the Northeast, in the same
fit. (Region exclusion in a global mode emits :math:`O(N^2)` constraints; on a
very large panel prefer ``per_unit`` or scoping the panel to the region.)

.. code-block:: python

   res = SYNDES({
       "df": df, "outcome": "Y", "unitid": "dma", "time": "date",
       "K": 3, "mode": "per_unit", "post_col": "post",
       "donor_region_col": "census_region",   # donors share the treated region
       "adjacency": dma_borders,              # contiguity matrix
       "exclude_bordering_donors": True,      # ...and never a bordering donor
   }).fit()

Gallery: designing the experiment on real geography
---------------------------------------------------

Because you are designing the experiment instead of accepting an observed
treatment, the choice of treated units and donors is a decision variable -- so
geography, spillover, budget, regional donor pools and forced markets all fold
straight into one optimisation. The examples below run on the bundled US DMA
contiguity matrix and metadata (`basedata/markets/
<https://github.com/jgreathouse9/mlsynth/tree/main/basedata/markets>`_), grouped
into the four `Census regions
<https://www.cdc.gov/nchs/hus/sources-definitions/geographic-region.htm>`_. The
geography is real; the sales outcome is a reproducible region-grouped factor
model (same-region markets co-move, after the grouped factor structure of Liao,
Shi & Zheng [RelaxSC]_), generated only so the snippets run end to end. Each
block below assumes this setup has run, and each needs a MIP solver
(SCIP).

.. code-block:: python

   import numpy as np
   import pandas as pd
   from mlsynth import SYNDES

   RAW = ("https://raw.githubusercontent.com/jgreathouse9/mlsynth/"
          "refs/heads/main/basedata/markets/")
   meta = pd.read_csv(RAW + "dma_metadata.csv")
   adj = pd.read_csv(RAW + "dma_adjacency.csv", index_col=0)   # 206x206 0/1 borders

   CDC = {**{s: "Northeast" for s in
             ["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"]},
          **{s: "Midwest" for s in
             ["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"]},
          **{s: "South" for s in
             ["DE", "FL", "GA", "MD", "NC", "SC", "VA", "DC", "WV", "AL", "KY",
              "MS", "TN", "AR", "LA", "OK", "TX"]},
          **{s: "West" for s in
             ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK", "CA", "HI",
              "OR", "WA"]}}
   meta["region"] = meta["state"].map(CDC)

   # A Midwest/South border zone with real cross-region borders.
   zone = meta[meta["state"].isin(["OH", "IN", "MI", "KY", "WV", "VA", "TN"])]
   names = [n for n in zone["dma_name"] if n in adj.index]
   zone = zone[zone["dma_name"].isin(names)].reset_index(drop=True)
   adj = adj.loc[names, names]                          # contiguity over the zone

   # Region-grouped linear factor model: same-region DMAs share loadings.
   rng = np.random.default_rng(11)
   T, T_post, r = 40, 8, 4
   reg = zone["region"].values
   Lam_g = {g: rng.normal(size=r) for g in sorted(set(reg))}
   Lam = np.array([Lam_g[g] for g in reg]) + 0.15 * rng.normal(size=(len(names), r))
   F = np.cumsum(rng.normal(size=(T, r)), axis=0)        # random-walk factors
   pop = np.round(rng.lognormal(12.5, 0.8, len(names))).astype(int)
   Y = 100 + rng.normal(0, 5, len(names)) + F @ Lam.T + rng.normal(0, 1, (T, len(names)))
   df = pd.DataFrame([
       {"dma": names[j], "week": t, "sales": float(Y[t, j]),
        "post": int(t >= T - T_post), "region": reg[j],
        "state": zone["state"][j], "population": int(pop[j])}
       for j in range(len(names)) for t in range(T)])

   # Shared keyword arguments for every design below.
   BASE = dict(df=df, outcome="sales", unitid="dma", time="week",
               post_col="post", mode="two_way_global", run_inference=False,
               solver="SCIP", gap_limit=0.2, time_limit=10.0)

Plain cardinality -- pick the 3 markets whose synthetic design fits best:

.. code-block:: python

   SYNDES({**BASE, "K": 3}).fit()

Force one market in and another out (it stays a donor) -- reach for this when
leadership has already committed to launching in a particular market, or when
you are contractually, legally, or operationally barred from treating one:

.. code-block:: python

   SYNDES({**BASE, "K": 3, "to_be_treated": ["Detroit, MI"],
           "not_to_be_treated": ["Cincinnati, OH"]}).fit()

No two treated markets in the same state (a ``cluster_col`` clique), or no two
sharing a border (the contiguity matrix) -- use this when treating two nearby
markets would let one contaminate the other's read (overlapping media buys,
cross-border shopping, commuting), which would bias the measured lift:

.. code-block:: python

   SYNDES({**BASE, "K": 3, "cluster_col": "state"}).fit()
   SYNDES({**BASE, "K": 3, "adjacency": adj, "spillover_threshold": 0.5}).fit()

Coverage quota -- at least one treated market in every region, for when
stakeholders need a read *everywhere* (not just the regions the optimizer finds
easiest to fit); and a size band -- only mid-sized markets are treatable (others
remain donors), because a market far larger than the donor pool cannot be
synthesized (its imbalance blows up) and a too-small one cannot power the test:

.. code-block:: python

   SYNDES({**BASE, "K": 3, "stratum_col": "region", "min_per_stratum": 1}).fit()
   SYNDES({**BASE, "K": 3, "size_col": "population",
           "min_size": 200_000, "max_size": 2_000_000}).fit()

Donor-pool rules. A treated market may borrow only from its own region; or only
from markets that do not border it; or -- the motivating case -- only from
non-bordering markets in its own region. Reach for these when you only trust
within-region comparisons (a national donor would compare apples to oranges) and
when a bordering market is itself partly treated by the very spillover you are
trying to measure, so it cannot serve as a clean counterfactual:

.. code-block:: python

   SYNDES({**BASE, "K": 3, "donor_region_col": "region"}).fit()
   SYNDES({**BASE, "K": 3, "adjacency": adj, "spillover_threshold": 0.5,
           "exclude_bordering_donors": True}).fit()
   SYNDES({**BASE, "K": 3, "donor_region_col": "region", "adjacency": adj,
           "spillover_threshold": 0.5, "exclude_bordering_donors": True}).fit()

In the global modes one shared donor vector forces the treated set into a single
region; switch to ``per_unit`` for a genuinely multi-region design, where each
treated market draws its own same-region, non-bordering donors:

.. code-block:: python

   SYNDES({**BASE, "K": 3, "mode": "per_unit", "donor_region_col": "region",
           "adjacency": adj, "spillover_threshold": 0.5,
           "exclude_bordering_donors": True}).fit()

Everything at once, returning a ranked menu. The restrictions constrain every
rung of the pool, so each of the (up to) ``top_K`` designs is a full
restriction-respecting solve with its own fit and power curve:

.. code-block:: python

   res = SYNDES({**BASE, "K": 4, "top_K": 12, "mode": "per_unit",
                 "cluster_col": "state", "adjacency": adj,
                 "spillover_threshold": 0.5, "donor_region_col": "region",
                 "exclude_bordering_donors": True,
                 "stratum_col": "region", "min_per_stratum": 1}).fit()
   for e in res.pool:                              # ranked menu of feasible designs
       print(sorted(e["markets"]), round(e["pre_fit_rmse"], 3), round(e["mde_pct"], 2))

If a restriction set is jointly unsatisfiable for the requested ``K``, SYNDES
raises a translated ``MlsynthEstimationError`` naming the restrictions instead
of returning a broken design; if it is satisfiable but only by fewer than
``top_K`` distinct designs, the menu simply returns however many are feasible.

Solution pool (``top_K``): a menu, not one answer
-------------------------------------------------

The MIP returns the single MSE-optimal design, but that is optimal for *fit
alone* -- it discards every other feasible design, some of which may be cheaper,
more detectable, or operationally preferable at a negligible fit cost. Setting
``top_K > 1`` returns a ranked pool of the best ``top_K`` distinct designs,
obtained by *no-good cuts*: after each solve the chosen treated set
:math:`S` is forbidden (:math:`\sum_{i \in S} D_i \le |S|-1`) and the MIP is
re-solved for the next-best design. The pool is attached as ``results.pool`` --
a list of dicts ranked by MSE. Each entry is *actionable*, not merely rankable:
it carries everything needed to deploy that design, not just the rank-1 winner
kept on ``results.design``. Its keys are:

* ``markets`` -- labels of the treated units (the design's arms).
* ``control_group`` -- labels of the donor units carrying nonzero control
  weight (the synthetic-control pool backing the treated arms).
* ``objective`` -- the MIP objective (fit) the design was ranked by.
* ``pre_fit_rmse`` -- root-mean-square pre-period contrast.
* ``mde_pct`` -- minimum detectable effect at the realised post horizon, as a
  percent of the treated baseline. This is the entry's ``power_curve`` value at
  that horizon (the Newey-West HAC MDE), so the headline number and the curve
  always agree.
* ``cost`` -- summed cost of the treated units (``None`` when no ``costs`` given).
* ``design`` -- the full :class:`~mlsynth.utils.syndes_helpers.structures.SYNDESDesign`
  for the entry, with its treated, control, and contrast weights.
* ``power_curve`` -- the entry's own :class:`~mlsynth.SYNDESPower` over horizons
  ``1..12`` (``None`` if the computation is degenerate), so every candidate is
  comparable on power, not just the rank-1 winner on ``results.power_curve``.

Because the objective only ranks fit, the value is precisely the re-scoring on
the dimensions it ignored: a manager can trade a small fit increase for lower
cost or higher power, then read the chosen entry's ``control_group`` and
``design`` weights to deploy it. ``top_K=1`` (default) is unchanged -- only the
optimum is returned and ``results.pool`` is ``None``.

The example below imports a subset of the GeoLift pre-test panel (a public
40-market marketing dataset) and returns a five-design menu:

.. code-block:: python

   import pandas as pd
   from mlsynth import SYNDES

   df = pd.read_csv(                                      # GeoLift_PreTest, 40 mkts x 90d
       "https://raw.githubusercontent.com/jgreathouse9/mlsynth/"
       "refs/heads/main/basedata/geolift_market_data.csv"
   )
   markets = sorted(df["location"].unique())[:8]         # 8-market subset keeps the MIP small
   df = df[df["location"].isin(markets)].copy()
   cut = sorted(df["date"].unique())[-14]                # last 14 days = post window
   df["post"] = (df["date"] >= cut).astype(int)

   # top_K=5 runs five MIPs (one per no-good cut), so expect ~a minute on SCIP.
   res = SYNDES({
       "df": df, "outcome": "Y", "unitid": "location", "time": "date",
       "K": 3, "mode": "two_way_global", "post_col": "post", "top_K": 5,
       "gap_limit": 0.2, "time_limit": 10.0,
   }).fit()

   print(sorted(res.design.selected_unit_labels.tolist()))   # the MSE-optimal design
   for d in res.pool:                                         # ranked menu, best fit first
       print("treated:", sorted(d["markets"]),
             "| control:", sorted(d["control_group"]),        # donors backing the SC
             "| obj:", round(d["objective"], 1),
             "| mde%:", round(d["mde_pct"], 3))
   # any entry is deployable: read its control group and weights, not just rank-1
   chosen = res.pool[1]
   print(chosen["control_group"], chosen["design"].control_weights)

The lesson is the whole point of the menu: the rank-1 design minimises MSE, but
fit is not power. On this subset the best-fitting design is not the most
detectable — a design ranked further down the pool, with an essentially
identical objective, can carry a materially smaller minimum detectable effect
(or a lower ``cost`` once ``costs`` is supplied). The menu lets you choose the
design that agrees with what you will actually deploy, instead of the one number
the optimiser happens to minimise.

Out-of-sample selection (``holdout_frac``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The MIP ranks designs by the *in-sample* pre-period contrast, so the winning
treated set is the one that balances best over the periods it was fit on. When
the treated unit moves with the donor pool only transiently, that tight balance
need not persist, and the in-sample optimum can overfit. Setting ``holdout_frac``
turns selection into a train/validate procedure, in the spirit of the holdout
split LEXSCM and MAREX use: the ``top_K`` candidate pool is learned on the
leading :math:`1 - \texttt{holdout\_frac}` of the pre-period, and the winner is
the candidate whose *held-out* contrast error on the trailing
``holdout_frac`` is smallest. For example, ``holdout_frac=0.3`` is a 70/30
split; the out-of-sample error of a design with contrast weights
:math:`\mathbf{c}` is :math:`\sqrt{\operatorname{mean}((\mathbf{Y}^{\text{val}}
\mathbf{c})^2)}`, the validation-tail analogue of ``pre_fit_rmse``.

The returned ``results.pool`` is then ranked by this out-of-sample error (rank-1
is the holdout winner kept on ``results.design``), and each entry carries an
``oos_rmse`` key alongside the in-sample ``pre_fit_rmse``. Holdout selection
needs a candidate pool to choose among, so ``top_K >= 2`` is required, and it
applies to every mode. Power and inference
are computed exactly as in the in-sample path. ``holdout_frac=None`` (the
default) leaves selection on the in-sample optimum, unchanged.

.. code-block:: python

   res = SYNDES({
       "df": df, "outcome": "Y", "unitid": "location", "time": "date",
       "K": 3, "mode": "two_way_global", "post_col": "post",
       "top_K": 5, "holdout_frac": 0.3,            # 70/30 train/validate
       "gap_limit": 0.2, "time_limit": 10.0,
   }).fit()

   for d in res.pool:                              # ranked by out-of-sample error
       print("treated:", sorted(d["markets"]),
             "| oos:", round(d["oos_rmse"], 3),
             "| in-sample:", round(d["pre_fit_rmse"], 3))

In the cross-method comparison, :func:`~mlsynth.compare_methods` defaults to this
holdout selection for SYNDES (``syndes_holdout_frac=0.3``), adds an ``oos_rmse``
column to the comparison table, and orders the SYNDES rows by it; pass
``syndes_holdout_frac=None`` to compare in-sample designs instead.

Information-criterion selection (``selection="ic"``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The holdout split spends part of the pre-period on validation, which is noisy
exactly when the pre-period is short -- the regime SYNDES is built for. An
information criterion avoids the split: it scores every candidate on the *whole*
pre-window and penalises the model-selection flexibility directly. Pouliot, Xie
& Liu [SCInfoCrit]_ show that in short-:math:`T_0` synthetic-control settings
such a criterion outperforms cross-validation / holdout. Setting ``selection="ic"``
ranks the ``top_K`` pool (solved on the full pre-period) by

.. math::

   \mathrm{IC}(d) = \mathrm{SSR}^{\text{pre}}(d)
                  + 2\,\hat{\sigma}^2\,\mathrm{df}(d),

mirroring Pouliot et al.'s :math:`\mathbb{E}\lVert \mathbf{Y} - \hat{\mathbf{Y}}
\rVert^2 + 2\sigma^2\,\mathrm{df}`. Here :math:`\mathrm{SSR}^{\text{pre}}` is the
in-sample contrast sum of squares; :math:`\mathrm{df} = \lvert A\rvert - 1` with
:math:`A` the active control donors (their closed form for the unpenalised SCM,
in which searching over *which* donors to use is free); and
:math:`\hat{\sigma}^2` is a Mallows-:math:`C_p`-style noise estimate -- the
best-fitting candidate's per-period contrast variance. The candidate with the
smallest IC wins, so a design that buys a tighter fit by activating more donors
is penalised for it.

The returned ``results.pool`` is ranked by IC (rank-1 is the winner on
``results.design``), and each entry carries an ``ic`` value and its ``df``.
Like holdout, IC selection needs ``top_K >= 2`` and a MIP mode; it does not use
``holdout_frac``. The ``selection`` field unifies the three rules -- ``None``
(default) infers ``"holdout"`` when ``holdout_frac`` is set and ``"in_sample"``
otherwise, so existing configs are unchanged.

.. code-block:: python

   res = SYNDES({
       "df": df, "outcome": "Y", "unitid": "location", "time": "date",
       "K": 3, "mode": "two_way_global", "post_col": "post",
       "top_K": 5, "selection": "ic",              # IC over the whole pre-window
       "gap_limit": 0.2, "time_limit": 10.0,
   }).fit()

   for d in res.pool:                              # ranked by information criterion
       print("treated:", sorted(d["markets"]),
             "| ic:", round(d["ic"], 1), "| df:", d["df"])

Pass ``syndes_options={"selection": "ic"}`` to :func:`~mlsynth.compare_methods`
to use IC selection there (it overrides the default holdout).

Ranking the menu by power
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each menu entry carries its own per-horizon ``power_curve`` (a
:class:`~mlsynth.SYNDESPower` over horizons ``1..12``), computed with the same
Newey-West machinery as the previous section, so the whole pool is comparable on
power -- not just the rank-1 winner on ``res.power_curve``. Reading an entry's
MDE at the horizon you plan to run is a single array lookup. The example below
takes a 20-market GeoLift subset and plots every menu design's MDE at horizon
:math:`h = 3`, sorted most-detectable first -- turning the menu into a power
ranking the MSE objective never sees:

.. code-block:: python

   import matplotlib.pyplot as plt
   import pandas as pd
   from mlsynth import SYNDES

   df = pd.read_csv(                                      # GeoLift_PreTest panel
       "https://raw.githubusercontent.com/jgreathouse9/mlsynth/"
       "refs/heads/main/basedata/geolift_market_data.csv"
   )
   markets = sorted(df["location"].unique())[:20]        # 20-market subset
   df = df[df["location"].isin(markets)].copy()
   cut = sorted(df["date"].unique())[-14]                # last 14 days = post window
   df["post"] = (df["date"] >= cut).astype(int)

   # top_K=6 runs six MIPs (one per no-good cut) -- expect ~a minute on SCIP.
   res = SYNDES({
       "df": df, "outcome": "Y", "unitid": "location", "time": "date",
       "K": 3, "mode": "two_way_global", "post_col": "post", "top_K": 6,
       "gap_limit": 0.2, "time_limit": 10.0,
   }).fit()

   H = 3                                                  # horizon to plan for
   scored = [("+".join(map(str, sorted(d["markets"]))),
              float(d["power_curve"].mde_percent[H - 1]))   # 1-indexed horizon
             for d in res.pool]
   scored.sort(key=lambda r: r[1])                        # smallest MDE -> left

   labels = [s[0] for s in scored]
   mde = [s[1] for s in scored]
   fig, ax = plt.subplots(figsize=(10, 4.5))
   ax.bar(range(len(mde)), mde, color="#4C72B0")
   ax.set_xticks(range(len(mde)))
   ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
   ax.set_ylabel(f"MDE at horizon {H} (% of treated baseline)")
   ax.set_xlabel("SYNDES menu design (treated set) -- most detectable first")
   ax.set_title(f"SYNDES top_K menu: minimum detectable effect at horizon {H}")
   fig.tight_layout()
   fig.savefig("syndes_menu_mde_h3.png", dpi=120)

Reading the bars left to right gives the designs in order of detectability at the
horizon you will actually run: the leftmost is the most powerful experiment in
the pool, which -- per the lesson above -- need not be the rank-1 (best-fitting)
design.

Pareto recommendation
---------------------

Ranking by power alone has the opposite blind spot to ranking by fit: the most
detectable design may balance the pre-period poorly. The honest object is the
trade-off between the two, so whenever a pool is produced ``SYNDES`` attaches a
recommendation to ``res.recommendation`` (a
:class:`~mlsynth.SYNDESRecommendation`), mirroring the LEXSCM recommender. It has
two parts.

First, a Pareto frontier on fit versus power, where fit is the pre-period RMSE
between the treated group and the weighted average of the controls (downwards)
and power is ``mde_pct`` at the realised horizon (downwards): the designs for
which neither can be improved without worsening the other. Dominated designs --
including, very often, the rank-1 best-fitting design, which buys its fit at the
cost of power -- are set aside. The frontier is always exposed in
``res.recommendation.pareto_ids`` for transparency, with cost as a tie-break,
not a third axis.

Second, a single recommended design picked by a GeoLift-style composite score:
each design is dense-ranked on fit and on power (best metric ranks first, exactly
as GeoLift's market-selection score aggregates its component ranks), and the two
ranks are combined with the configurable ``power_weight`` / ``fit_weight``
(normalised to sum to one; default ``0.51`` / ``0.49``, a slight preference for
power). The smallest combined score wins, with cost then pre-period RMSE breaking
ties. Selection never raises: with no design whose MDE is finite it falls back to
the best-fitting design and reports ``status="POWER_NOT_ESTABLISHED"``; with no
pool, ``status="EMPTY"``.

.. code-block:: python

   import pandas as pd
   from mlsynth import SYNDES

   df = pd.read_csv(                                      # GeoLift_PreTest panel
       "https://raw.githubusercontent.com/jgreathouse9/mlsynth/"
       "refs/heads/main/basedata/geolift_market_data.csv"
   )
   markets = sorted(df["location"].unique())[:20]        # 20-market subset
   df = df[df["location"].isin(markets)].copy()
   cut = sorted(df["date"].unique())[-14]
   df["post"] = (df["date"] >= cut).astype(int)

   # top_K=6 runs six MIPs -- expect ~a minute on SCIP. power_weight/fit_weight
   # default to 0.51/0.49; raise power_weight to prefer detectability harder.
   res = SYNDES({
       "df": df, "outcome": "Y", "unitid": "location", "time": "date",
       "K": 3, "mode": "two_way_global", "post_col": "post", "top_K": 6,
       "gap_limit": 0.2, "time_limit": 10.0,
   }).fit()

   rec = res.recommendation
   print(rec.status, rec.weights)                        # 'OK' {'power':0.51,'fit':0.49}
   print(rec.winner.design_id, rec.winner.markets)       # the recommended design
   print(rec.winner.control_group)                       # its synthetic-control donors
   print(rec.pareto_ids)                                 # fit-power Pareto frontier
   print(pd.DataFrame(rec.table))                        # every design, scored + flagged

Designs are numbered by fit: ``D1`` is always the best-fitting design (smallest
pre-period RMSE), ``D2`` the next, and so on. The recommended design need not be
``D1`` -- when power outweighs fit it is a higher-numbered design with a smaller
MDE, which is exactly the trade-off the recommendation surfaces.

When ``display_graph=True`` and a pool exists, two figures are drawn: Panel A,
the normal SYNDES design plot (synthetic treated vs synthetic control), and
Panel B, this fit-versus-power Pareto frontier with the recommended design
starred (x-axis: the pre-period RMSE). Panel B can also be drawn on its own with
:func:`~mlsynth.utils.syndes_helpers.plotter.plot_syndes_pareto`. Both render in
the in-house mlsynth plot style.

Comparing designs across methods (SYNDES vs LEXSCM)
----------------------------------------------------

SYNDES and :doc:`lexscm` use different optimisers but share a grammar:
each emits a design that reduces to a unit-level contrast
:math:`\mathbf{c} = \mathbf{w}_{\text{treated}} - \mathbf{w}_{\text{control}}`
(both sides summing to one) over the same panel. From :math:`\mathbf{c}` two
comparable numbers follow -- the pre-period fit RMSE
:math:`\sqrt{\operatorname{mean}((\mathbf{Y}_{\text{pre}}\mathbf{c})^2)}` and,
by injecting a known effect at a fixed horizon, a minimum detectable effect. So
the two methods' designs can be placed on one fit-versus-power plane and their
Pareto frontiers overlaid.

The one rule that keeps the comparison honest is that the MDE must be computed by
a single shared harness for both methods -- same horizon, same effect grid, same
moving-block permutation null, same baseline -- so the frontier gap reflects the
designs, not two different power methodologies.
:mod:`mlsynth.utils.design_compare` does exactly this. It rests on the fact that
adding an effect :math:`\tau` to the treated units shifts the contrast mean
:math:`\mathbf{y}_t^\top\mathbf{c}` by exactly :math:`\tau` (the treated weights
sum to one), so the length-:math:`h` block-mean null shifted by :math:`\tau` is
the alternative, and the power at :math:`\tau` is the share of that shifted null
clearing the two-sided critical value.

The example fixes the horizon at five post-periods and overlays both frontiers on
a 40-market marketing panel (all 40 markets):

:func:`~mlsynth.compare_methods` is the one-call wrapper: feed it the common
options (panel, treated-set size, horizon, post window) plus any per-method
overrides, and it fits both estimators and scores them on the shared plane,
returning the comparison in dataframe (``.table``) and plot (``.plot()``) form.

.. code-block:: python

   import pandas as pd
   from mlsynth import compare_methods

   df = pd.read_csv(                                       # 40-market marketing panel
       "https://raw.githubusercontent.com/jgreathouse9/mlsynth/"
       "refs/heads/main/basedata/geolift_test_data.csv"
   )                                                       # all 40 markets

   cmp = compare_methods(
       df, outcome="Y", unitid="location", time="date",
       treated_size=3, horizon=5, n_post=5, top_K=6,       # only five post-periods
       methods=("SYNDES", "LEXSCM"),
       syndes_options={"gap_limit": 0.05, "time_limit": 20.0},  # ~2 min for SYNDES
       lexscm_options={"top_K": 4, "top_P": 3, "n_sims": 40, "max_shortlist": 4},
   )
   print(cmp.table[["method", "label", "fit_rmse", "mde_pct", "pareto"]])
   cmp.plot()                                              # overlaid frontiers

``cmp.table`` has one row per design scored on the shared plane (``fit_rmse``,
``mde_pct`` at horizon five) with a per-method ``pareto`` flag, and ``cmp.plot()``
overlays the two frontiers so you can read directly which method's designs
dominate, and where. ``cmp.syndes`` and ``cmp.lexscm`` keep the underlying fits
for further inspection. To do it by hand instead -- fit each method yourself and
pass the designs through :func:`~mlsynth.from_syndes` / :func:`~mlsynth.from_lexscm`
into :func:`~mlsynth.compare_pareto` -- see those functions.

Verification
------------

.. note::

   Simulation (all three designs). Following the paper's Section 5, each
   replication draws a fresh noisy panel (stationary AR(1) factors + unit
   levels), re-solves the design MIP on the pre-period, estimates the ATT on
   the post-period and runs the moving-block permutation test. Setup:
   :math:`N=10` units, :math:`T_{\text{pre}}=18`, :math:`T_{\text{post}}=6`,
   :math:`K=3`, :math:`\sigma=0.25`, 40 replications; the effect is injected at
   :math:`\tau` equal to the mean analytic MDE (0.165). Rejection at the 5%
   level:

   .. list-table::
      :header-rows: 1
      :widths: 26 12 12 12 10 10

      * - design
        - MDE
        - bias
        - RMSE
        - size
        - power
      * - ``per_unit``
        - 0.157
        - 0.020
        - 0.098
        - 0.12
        - 0.50
      * - ``two_way_global``
        - 0.166
        - 0.013
        - 0.095
        - 0.12
        - 0.50
      * - ``one_way_global``
        - 0.171
        - -0.004
        - 0.115
        - 0.23
        - 0.45
      * - random DiM (baseline)
        - --
        - 0.096
        - 0.982
        - 0.15
        - 0.25

   The paper's headline result reproduces: all three SYNDES designs are
   approximately unbiased and cut estimator RMSE roughly ten-fold versus
   a randomized difference-in-means design (``~0.10`` vs. ``0.98``). The
   moving-block permutation test is mildly over-sized / under-powered at this
   short pre-period -- the design-optimized contrast tightens the pre-period
   permutation null, and the analytic MDE is a normal-theory benchmark -- a
   finite-sample inference caveat (the authors note correct sizes hold "under
   rather strong assumptions") that shrinks as the pre-period grows. The
   simulation script ships alongside the estimator's tests.

A second, data-faithful replication reproduces the paper's own Monte Carlo
(Section 5, Table 1) on the exact BLS unemployment panel the authors use
(``basedata/urate_cps.csv``, footnote 4): each simulation samples a 10×10 panel,
the design selects :math:`K \in \{3, 7\}` treated units on the pre-period, a
homogeneous ``0.05`` effect is added to the treated post-periods, and the ATET
RMSE (×1000) is compared to Table 1. mlsynth's three design modes land at
``8.7 / 9.2 / 9.2`` (``K=3``) and ``7.7 / 9.0 / 9.0`` (``K=7``) against the
paper's ``8.5 / 8.4 / 8.5`` and ``8.3 / 8.4 / 8.5``, and all beat the randomized
difference-in-means baseline — the paper's headline. See
:doc:`replications/syndes`; run it with
``python benchmarks/run_benchmarks.py syndes_bls``.

The two-way branch and bound above the candidate limit has a regression gate
of its own. `benchmarks/cases/syndes_bnb_work.py
<https://github.com/jgreathouse9/mlsynth/blob/main/benchmarks/cases/syndes_bnb_work.py>`_
pins the nodes it bounds, the semidefinite relaxations it solves, the designs it prices and its
work in the cost model's seconds on fixed panels, beside the design and
whether it matches the enumeration's. See :doc:`replications/bnb_work`.

Core API
--------

.. automodule:: mlsynth.estimators.syndes
   :members:
   :undoc-members:
   :show-inheritance:

Configuration
-------------

.. autoclass:: mlsynth.config_models.SYNDESConfig
   :members:
   :undoc-members:

Result Containers
-----------------

``SYNDES.fit()`` returns a
:class:`~mlsynth.utils.syndes_helpers.structures.SYNDESResults`, bundling the
optimized :class:`~mlsynth.utils.syndes_helpers.structures.SYNDESDesign`
(assignment, treated/control/contrast weights, the pre-period
``contrast_series`` and ``pre_fit_rmse``, objective value), the prepared
:class:`~mlsynth.utils.syndes_helpers.structures.SYNDESInputs`, and optional
:class:`~mlsynth.utils.syndes_helpers.structures.SYNDESInference`. The

.. automodule:: mlsynth.utils.syndes_helpers.structures
   :members:
   :undoc-members:
   :show-inheritance:

In addition, ``SYNDES.fit()`` attaches a
:class:`~mlsynth.utils.post_fit.SyntheticControlPostFit` as
``results.post_fit`` — the standardized diagnostics container shared with
the rest of the MAREX family (LEXSCM / MAREX / PANGEO). It carries the ATE
/ total effect / percentage lift / per-period gap, pre- and post-period
RMSEs, the inference triple (p-value, CI), and a
:class:`~mlsynth.utils.post_fit.PowerAnalysis` block with the headline MDE
and the MDE-versus-horizon curve.

.. autoclass:: mlsynth.utils.post_fit.SyntheticControlPostFit
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: mlsynth.utils.post_fit.PowerAnalysis
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: mlsynth.utils.post_fit.MDEPoint
   :members:
   :undoc-members:
   :show-inheritance:

Helper Modules
--------------

Data preparation -- the only DataFrame touchpoint: pivots to wide pre/post
matrices and builds the unit/time ``IndexSet``\es.

.. automodule:: mlsynth.utils.syndes_helpers.setup
   :members:
   :undoc-members:

The CVXPY objective/constraint builders for the three MIP formulations.

.. automodule:: mlsynth.utils.syndes_helpers.formulation
   :members:
   :undoc-members:

The solver wrapper: builds the MIP, applies optional budget constraints, solves,
and extracts the assignment, weights, and pre-period prediction.

.. automodule:: mlsynth.utils.syndes_helpers.optimization
   :members:
   :undoc-members:

The exact one-way backend: enumeration under the ridge bound, pricing in bound
order, and above the candidate limit the two-way branch and bound with one-way's
leaves.

.. automodule:: mlsynth.utils.syndes_helpers.one_way_exact
   :members:

The exact two-way backend above the candidate limit: the node bounds, their
certificate in exact arithmetic, and the branch and bound.

.. automodule:: mlsynth.utils.syndes_helpers.branch
   :members:

The moving-block permutation test (shared contrast dispatch across modes).

.. automodule:: mlsynth.utils.syndes_helpers.inference
   :members:
   :undoc-members:

The minimum-detectable-effect power analysis (Newey-West long-run SE).

.. automodule:: mlsynth.utils.syndes_helpers.power
   :members:
   :undoc-members:

Pareto recommendation -- the composite-score selector that builds
``res.recommendation`` from the solution pool:

.. automodule:: mlsynth.utils.syndes_helpers.select
   :members:
   :undoc-members:

Cross-method comparison -- score SYNDES and LEXSCM designs on one shared
fit-vs-power plane:

.. automodule:: mlsynth.utils.design_compare
   :members:
   :undoc-members:

Standardized post-fit (shared across the MAREX family) — the
:func:`~mlsynth.utils.post_fit.compute_post_fit` /
:func:`~mlsynth.utils.post_fit.compute_power_analysis` /
:func:`~mlsynth.utils.post_fit.compute_smd` helpers that populate
``res.post_fit`` live outside this package so LEXSCM, MAREX, and PANGEO
all consume the same diagnostics machinery:

.. automodule:: mlsynth.utils.post_fit
   :members:
   :undoc-members:
   :show-inheritance:
