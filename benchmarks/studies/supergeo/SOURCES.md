# Sources: the supergeo study

One entry per source, in the form `agents/agents_citations.md` sets. This file
was started with the phase 4 roadmap update and holds the sources that update
cites; the sources the roadmap's earlier phases cite are still to be entered.
Uploaded PDFs are not committed; each entry records the version and what was
read.

## chen2023supergeo
- Reference: Chen, A., Doudchenko, N., Jiang, S., Stein, C., & Ying, B. (2023).
  "Supergeo Design: Generalized Matching for Geographic Experiments."
  arXiv:2301.12044v1 (28 Jan 2023).
- Read: sections 1 and 2 (pp. 1-8), from the PDF's extracted text, page
  numbers from the printed footers.
- Used for:
  - When units are aggregated, the covariates used for matching are added up
    (section 1, p. 4; the authors call this an assumption of the current paper).
  - The treated half of each supergeo pair is chosen by a fair coin after the
    pairs are formed (section 2, p. 7).
  - The design objective and the variance of the iROAS estimator,
    Var(theta_hat) = sum_k (Z_{G_k,+} - Z_{G_k,-})^2 / B^2 (section 2, eq. (3),
    p. 8), under a homogeneous effect and a fixed budget (Assumptions 1 to 3).
- Checks: none second-hand.

## wing2024stacked
- Reference: Wing, C., Freedman, S. M., & Hollingsworth, A. (2024). "Stacked
  Difference-in-Differences." NBER Working Paper 32054, January 2024.
- Read: the full PDF's extracted text; sections 4 and 5 (pp. 12-18) in detail,
  page numbers from the printed footers.
- Used for:
  - The trimmed aggregate ATT weights each sub-experiment's ATT by its share of
    the treated units (section 4, eq. (2), p. 12).
  - The population-weighted ATT and the sample-share-weighted ATT, with the
    treatment and control weights that identify each (Table 1, p. 13).
  - The unweighted stacked regression weights treatment and control trends
    differently across sub-experiments, and the corrective weight Q_sa (1 for
    treated, (N_a^D / N^D) / (N_a^C / N^C) for control) weights them equally,
    so the weighted stacked DID equals the target aggregate (section 5.3,
    pp. 17-18). Conditions: common trends and no anticipation within each
    sub-experiment, weights fixed across event time.
- Checks: none second-hand.

## yamamoto2014ffkm
- Reference: Yamamoto, M., & Terada, Y. (2014). "Functional factorial K-means
  analysis." Computational Statistics and Data Analysis 79, 133-148.
- Read: pp. 133-139, from the PDF's extracted text, page numbers from the
  running heads.
- Used for: when the part of the data that carries the cluster structure has no
  substantial correlations and a masking part is present, a dimension reduction
  chosen without the cluster structure (the FPCK method, and tandem analysis)
  can fail to find the true clusters (section 2, p. 136).
- Checks: none second-hand.

## malinen2014balanced
- Reference: Malinen, M. I., & Franti, P. (2014). "Balanced K-Means for
  Clustering." In Structural, Syntactic, and Statistical Pattern Recognition
  (S+SSPR 2014), LNCS 8621, pp. 32-41. Springer.
- Read: pp. 32-36, from the PDF (page 35 located by extracting it alone).
- Used for: the assignment step fixes the cluster sizes by assigning points to
  n pre-allocated slots (n/k per cluster, sizes differing by at most one when k
  does not divide n) and solving the assignment problem with the Hungarian
  algorithm (section 2, p. 35).
- Checks: our use (`scipy.optimize.linear_sum_assignment` on the slot costs)
  was checked against brute force with the cluster sizes held fixed.

## shaw2025asd
- Reference: Shaw, C. (2025). "Adaptive Supergeo Design: A Scalable Framework
  for Geographic Marketing Experiments." arXiv:2506.20499v2 (30 Jun 2025).
- Read: Appendix A (p. 21), from the PDF's extracted text.
- Used for: nothing. PANGEO's docs no longer cite this paper or its predecessor
  (Optimized Supergeo Design).
- Checks: failed. Lemma A.3 ("Hierarchical clustering fidelity", p. 21) states
  that if rho_in - rho_out > 2 Delta, Ward-linkage HAC exactly recovers the
  true communities, citing "Theorem 3 of [24]", where [24] is von Luxburg
  (2010), "Clustering stability: an overview". That paper has no Theorem 3 and
  nothing on Ward linkage (see vonluxburg2010stability). The lemma's claim is
  unsupported by its citation, and the paper's results that rest on it (the
  design-cost bound of Lemma A.4) are unchecked.

## vonluxburg2010stability
- Reference: von Luxburg, U. (2010). "Clustering stability: an overview."
  arXiv:1007.1075v1 (7 Jul 2010).
- Read: the whole paper, from the PDF's extracted text, searched for every
  numbered theorem and for "Ward".
- Used for: the check of shaw2025asd's Lemma A.3 only.
- Checks: the theorems named in the text are Theorems 1, 2 and 6; no Theorem 3
  appears, and "Ward" occurs only inside other words and in one reference's
  author list. The journal version (Foundations and Trends in Machine Learning
  2(3), 235-274, as Shaw cites it) was not read, so the check is against the
  arXiv version.

## sergin2025lrtsd
- Reference: Sergin, N. D., Hu, J., Li, Z., Zhang, C., Tsung, F., & Yan, H. (2025).
  "Low-Rank Robust Subspace Tensor Clustering for Metro Passenger Flow
  Modeling." INFORMS Journal on Data Science 4(1), 33-50.
  doi:10.1287/ijds.2022.0028.
- Read: the abstract, the section headings, section 3.3 and Algorithm 1
  (pp. 38-39), from the PDF's extracted text, page numbers from the running
  heads.
- Used for: the partial Tucker decomposition on the non-clustering modes,
  L = C x_2 U_2 x_3 U_3 with a core C in R^{N x P2 x P3} that keeps the sample
  mode, orthonormal U_2 and U_3, and clustering done on the core (section 3.3,
  eq. (1), p. 39). The roadmap uses only this embedding; the paper's
  self-expressive subspace clustering and sparse anomaly term are not used.
- Checks: none second-hand.

## zhang2018lrrhtd
- Reference: Zhang, J., Li, X., Jing, P., Liu, J., & Su, Y. (2018). "Low-Rank
  Regularized Heterogeneous Tensor Decomposition for Subspace Clustering."
  IEEE Signal Processing Letters 25(3), 333-337.
- Read: the whole letter, from the PDF's extracted text.
- Used for: its clustering step is k-means on the rows of the low-rank
  sample-mode factor Z (section III, Algorithm 1, step 16), the embedding the
  Tucker POC compares against. Its experiments are two face-image datasets
  (CBCL, ORL) scored against image labels.
- Checks: none second-hand.

## baldacci2008vrp
- Reference: Baldacci, R., Christofides, N., & Mingozzi, A. (2008). "An exact
  algorithm for the vehicle routing problem based on the set partitioning
  formulation with additional cuts." Mathematical Programming, Ser. A 115,
  351-385. doi:10.1007/s10107-007-0178-5.
- Read: the abstract and section 4.1 (p. 360), from the PDF's extracted text;
  the page located by extracting it alone.
- Used for: the exact method solves the problem reduced to the routes whose
  reduced cost, at the dual solution of the bounding procedure, is smaller than
  the gap between a valid upper bound and the bound, with an integer
  programming solver (section 4.1, p. 360). The upper bound is a valid one.
- Checks: this is the origin wang2023fmrsp credits for the reduced problem;
  checked here.

## wang2023fmrsp
- Reference: Wang, S., Baldacci, R., Yu, Y., Zhang, Y., Tang, J., Luo, X., &
  Sun, W. (2023). "An Exact Method for a First-Mile Ridesharing Problem."
  Transportation Science 57(6), 1581-1604. doi:10.1287/trsc.2022.0139.
- Read: the abstract and sections 4.3 and 4.4 (pp. 1590-1592), from the PDF's
  extracted text, page numbers from the running heads.
- Used for: the primal heuristic that guesses the upper bound as
  (1 + alpha) times the lower bound (alpha = 0.03), enumerates the routes in
  that gap, solves the reduced problem, repeats with the design found as the
  new bound, and stops with a proof when the reduced problem is complete
  (section 4.3, p. 1591).
- Checks: the reduced problem is credited to baldacci2008vrp, checked at its
  origin.

## sato2019modularity
- Reference: Sato, K., & Izunaga, Y. (2019). "An enhanced MILP-based
  branch-and-price approach to modularity density maximization on graphs."
  Computers and Operations Research 106, 236-245.
- Read: the abstract, the contributions list (pp. 237-238) and sections 3.1 to
  3.3 (pp. 239-240), from the PDF's extracted text, page numbers located by
  extracting pages alone.
- Used for: the set-packing relaxation of the restricted master (the
  set-covering relaxation of Sato and Fukumura for minimisation), restoring a
  constraint when it is over-satisfied (section 3.2, p. 239); generating
  several vertex-disjoint columns per pricing round (section 3.3, p. 240); the
  same-or-different branching rule (section 3.1, p. 239).
- Checks: Sato and Fukumura (2012) is cited through this paper and not read.

## sherali1996spp
- Reference: Sherali, H. D., & Lee, Y. (1996). "Tighter representations for
  set partitioning problems." Discrete Applied Mathematics 68, 153-167.
- Read: the abstract and sections 1 to 4 (pp. 153-163), from the PDF's
  extracted text (a scan with an OCR layer), page numbers located by
  extracting pages alone.
- Used for: the level-d relaxation multiplies the cover rows by every product
  of d variables; the first level SPP_1 keeps, for each column k and each row
  i that k does not cover, x_k = sum of w_(jk) over the columns j covering i
  that share no row with k (eqs. (12)-(14), p. 158). It implies Balas's
  elementary inequalities (Proposition 2, p. 159), and fixing w_(jk) = 0 for
  the columns j outside a set Q makes x_k <= sum over Q of x_j valid
  (Proposition 4, p. 160). The roadmap's RLT-2 is this first level, with the
  pairs restricted to those that fit in the gap.
- Checks: none second-hand.

## sherali2025rlt
- Reference: Sherali, H. D., & Adams, W. P. (2025). "Reformulation-Linearization
  Techniques for Mixed-Discrete Optimization Problems." In Handbook of
  Combinatorial Optimization, Springer. doi:10.1007/978-1-4614-6624-6_45-1.
- Read: the pages cited below, from the PDF's extracted text; printed page
  numbers equal the PDF's (checked on pp. 14, 19 and 47).
- Used for: for set partitioning, published valid inequalities are captured
  within the first two levels (p. 14, after Sherali and Lee); level-1 and
  level-2 dual ascent bounds for the QAP (p. 19); RLT LPs are large and
  degenerate, and Lagrangian dual schemes are recommended for them (p. 47).
- Checks: the set-partitioning claim is checked at its origin, sherali1996spp.

## adams2007qap
- Reference: Adams, W. P., Guignard, M., Hahn, P. M., & Hightower, W. L.
  (2007). "A level-2 reformulation-linearization technique bound for the
  quadratic assignment problem." European Journal of Operational Research
  180(3), 983-996.
- Read: the abstract, sections 3, 4.1 and 5, and Table 2, from the PDF's
  extracted text; for the phase 5g measurement, the Lemma (p. 987) and the
  dual-ascent strategy with Observations 2 and 3 (pp. 989-990), page numbers
  from the printed headers.
- Used for: the level-2 LP is "large in size and highly degenerate" and is
  solved by a dual ascent over a Lagrangian subproblem with block-diagonal
  structure (section 5); the ascent's lower bound at each step (section 3);
  2,897 s for 200 iterations on the size-20 instance (Table 2).
  - A linear program whose block constraints scale with one variable x_i is
    solved by moving the block's optimal value onto x_i's cost (Lemma, p. 987).
  - The ascent's steps: the master's coefficients spread over the block
    variables (Step 2a); before a block is solved, the costs of each pair of
    mirrored variables are pooled and the block takes 70% of the pool for the
    first variable of the pair met and 100% for the second (Step 3b); the
    master's value moves into the constant (Step 3c); every variable enters
    Step 1 with a nonnegative reduced cost, so the bounds do not decrease
    (p. 990; the remarks on p. 991).
- Checks: none second-hand.

## bulhoes2018cspp
- Reference: Bulhoes, T., Pessoa, A., Protti, F., & Uchoa, E. (2018). "On the
  complete set packing and set partitioning polytopes: Properties and rank 1
  facets." Operations Research Letters 46, 389-392.
- Read: pp. 389-391, from the PDF's extracted text.
- Used for: rank-1 multipliers, of which subset-row cuts (1/2 on three rows)
  are one family; the families on 4 and 5 rows that vehicle-routing solvers
  use (section 3.2, p. 391).
- Checks: none second-hand.

## zanetti2023ot
- Reference: Zanetti, F., & Gondzio, J. (2023). "An Interior-Point-Inspired
  algorithm for Linear Programs arising in Discrete Optimal Transport."
  INFORMS Journal on Computing, doi:10.1287/ijoc.2022.0184; arXiv:2206.11009v2
  (read); code github.com/INFORMSJoC/2022.0184 (MIT licence).
- Read: sections 3.2 to 3.5, 4.2, 4.3 and 5.4 (pp. 6-14 and 19-20 of the arXiv
  version), from the PDF's extracted text; the code's LinearSolver.m, mypcg.m,
  updateindexred_full.m, updateindexred_heuristic.m and OT_IPM.m, read from
  the raw files by a subagent.
- Used for: one interior-point step per support, then pricing; entering at
  v = s = sqrt(mu); leaving when small near convergence (section 3.2); pricing
  over cheap columns between full pricing passes (section 3.4); incomplete-
  Cholesky PCG switched to a direct factorisation when the support stops
  shrinking (sections 4.2, 4.3); the code's thresholds: enter at reduced cost
  below -1e-3, leave below 1e-6, at most m each, full pricing every third
  iteration.
- Checks: none second-hand. The switching argument rests on transport's
  chordal structure (section 4.1), which the pair relaxation does not have.

## andersen1996implementation
- Reference: Andersen, E. D., Gondzio, J., Meszaros, C., & Xu, X. (1996).
  "Implementation of interior-point methods for large scale linear programs."
  In T. Terlaky (ed.), Interior Point Methods of Mathematical Programming,
  Kluwer, chapter 6, pp. 189-252.
- Read: section 6.1 (pp. 190-192) and section 6.4 (pp. 210-213), from the PDF's
  extracted text.
- Used for: iterative methods are "not competitive in general case" for lack of
  a good cheap preconditioner (section 6.4); the normal equations suffer from
  dense columns, treated by a Schur complement, and the augmented system allows
  sparser factors and handles free variables (pp. 210-213).
- Checks: none second-hand.

## andersen2000mosek
- Reference: Andersen, E. D., & Andersen, K. D. (2000). "The MOSEK interior
  point optimizer for linear programming: an implementation of the homogeneous
  algorithm." In H. Frenk et al. (eds.), High Performance Optimization, Kluwer,
  chapter 8, pp. 197-232.
- Read: sections 4 to 5.1 (pp. 204-213) and section 8 (p. 220), from the PDF's
  extracted text.
- Used for: with eta = 1 - gamma, the infeasibility and the complementarity gap
  are reduced at the same rate (eqs. (8.10) and (8.11), p. 205); the KKT block
  is nonsingular if A has full row rank, "which we assume" (p. 211); the
  preprocessing checks full row rank first (section 8, p. 220).
- Checks: the row-rank technique is credited to E. D. Andersen, Optimization
  Methods and Software 6 (1995) 219-227, not read.

## andersen1995presolve
- Reference: Andersen, E. D., & Andersen, K. D. (1995). "Presolving in linear
  programming." Mathematical Programming 71, 221-245.
- Read: section 3 (pp. 223-232), from the PDF's extracted text, page numbers
  from the running heads.
- Used for: a singleton row fixes its variable (rule (v), p. 224); a forcing
  constraint fixes every variable in it, and its variables are "structurally
  degenerate" (rule (x), p. 226); with linearly dependent rows the
  interior-point linear system is singular (section 3.5, p. 229).
- Checks: none second-hand.

## im2023degeneracy
- Reference: Im, H., & Wolkowicz, H. (2023). "Revisiting Degeneracy, Strict
  Feasibility, Stability, in Linear Programming." arXiv version of 9 January
  2023 (EJOR submission).
- Read: the abstract and section 2.2 (pp. 5-7), from the PDF's extracted text,
  page numbers from the footers.
- Used for: without strict feasibility every basic feasible solution is
  degenerate (abstract); the theorem of the alternative: either some x > 0 has
  Ax = b, or some y gives 0 != z = A'y >= 0 with b'y = 0, and then x_i = 0
  wherever z_i > 0 for every feasible x (Proposition 2.2, p. 6, the exposing
  vector); for an LP one step suffices (footnote 3, p. 6); every facial
  reduction step makes at least one constraint redundant (Lemma 2.3, p. 7).
- Checks: Proposition 2.2 is credited to [22, Theorem 3.1.3], not read.

## mosek2026toolbox
- Reference: MOSEK ApS. MOSEK Optimization Toolbox for MATLAB, release 11.2.9
  (20 November 2026).
- Read: sections 8.1 and 13.3.4, from the PDF's extracted text.
- Used for: the layout of the prototypes' logs: the four parts of the optimizer
  log (section 8.1) and the interior-point iteration columns ITE, PFEAS, DFEAS,
  GFEAS, PRSTATUS, POBJ, DOBJ, MU, TIME (section 13.3.4).
- Checks: none second-hand.


## fischetti2010benders
- Reference: Fischetti, M., Salvagnin, D., & Zanette, A. (2010). "A note on the
  selection of Benders' cuts." Mathematical Programming, Series B, 124,
  175-182.
- Read: sections 1 and 2 (pp. 175-178), from the PDF's extracted text, page
  numbers from the running heads.
- Used for: Benders separation restated as a feasibility problem, a violated
  cut existing exactly when the extended slave (4) is infeasible, the cuts
  being the rays of the dual slave (5) (pp. 176-177); the cut-generating LP
  with the violation as objective and a normalisation sum w_i pi_i + w_0 pi_0
  = 1 (eq. (7), p. 177); every weight 1 as the choice that looks for an
  infeasible subsystem of small cardinality, and weight 0 for the rows that do
  not depend on x (p. 177 and eq. (8), p. 178). In `rlt_ipm/benders_pairs.py`
  every row of the pair system depends on x, so every weight is 1.
- Checks: the characterisation of minimal infeasible subsystems by the vertices
  of the alternative polyhedron is credited to Gleeson and Ryan [11], not read.

## bonami2005rank1
- Reference: Bonami, P., & Minoux, M. (2005). "Using rank-1 lift-and-project
  closures to generate cuts for 0-1 MIPs, a computational investigation."
  Discrete Optimization, 2, 288-307.
- Read: section 2.5 (pp. 293-295), from the PDF's extracted text, page numbers
  from the running heads.
- Used for: optimising over a rank-1 lift-and-project closure by Benders
  decomposition, the master in the original variables and one cone LP per
  disjunction finding an extreme ray that gives a violated cut (pp. 294-295);
  only the cuts binding when the loop ends are kept, at most n of them under
  non-degeneracy (p. 295, items (1) and (2)).
- Checks: none second-hand.

## sherali2013benders
- Reference: Sherali, H. D., & Lunday, B. J. (2013). "On generating maximal
  nondominated Benders cuts." Annals of Operations Research, 210, 57-72.
- Read: the abstract (p. 57) only, from the PDF's extracted text.
- Used for: one sentence in `rlt_ipm/benders_pairs.py`: maximal nondominated
  cuts through a small perturbation of the subproblem's right-hand side, a
  cut selection not tried here.
- Checks: the body was not read; nothing beyond the abstract is cited.

## marti2016howlong
- Reference: Marti, G., Andler, S., Nielsen, F., & Donnat, P. (2016).
  "Clustering Financial Time Series: How Long is Enough?" Proceedings of
  IJCAI 2016. arXiv:1603.04017v2.
- Read: the TeX source of the arXiv version (`ijcai16.tex`), sections 2.3, 3.2,
  4, 5 and 6. The source carries no page numbers, so claims are cited by
  section.
- Used for: the hierarchical correlation block model and the distance
  (1 - rho) / 2 (section 2.3); the separability condition for space-conserving
  linkage algorithms, the largest distance within a cluster below the smallest
  between clusters (condition (S1)), the stronger condition for Ward's method,
  which grows with the largest cluster's size, and the sufficiency of (S1) for
  k-means with a farthest-point start (section 3.2); the concentration bound of
  order sqrt(log N / T) and their remark that it is uninformative at realistic
  N and T (sections 4 and 5); the simulation of N = 265 series, T from 10 to
  500, in which Ward's method had converged after 250 observations and single
  and average linkage had not after 500 (sections 5.2 and 5.3); the critical T
  growing without bound as the within-block correlation falls to 0.08
  (section 6).
- Checks: the k-means statement rests on Ryabko (2010), Theorem 1, and the
  concentration bound on Liu et al. (2012); neither was read.

## holder2024kmeans
- Reference: Holder, C., Bagnall, A., & Lines, J. (2024). "On time series
  clustering with k-means." arXiv:2410.14269v1.
- Read: the TeX source (`main.tex`), sections 2, 4 and 6.
- Used for: Lloyd's algorithm with one distance through initialisation,
  assignment, averaging and stopping (section 4.4 and the conclusions); random
  starts with 10 restarts, the lowest objective kept, give far less variable
  results than a single start (section 4.1); an empty cluster takes the series
  farthest from its centroid (section 4.3); dynamic time warping with
  arithmetic-mean centroids does worse than Euclidean distance (section 6).
- Checks: none second-hand.

## mattera2025portfolio
- Reference: Mattera, R., Scepi, G., & Kaur, P. (2025). "Time series
  clustering for high-dimensional portfolio selection: a comparative study."
  Soft Computing, 29, 4219-4231.
- Read: the abstract, section 2 in part, section 3 to eq. (12) and the
  conclusions, from the PDF's extracted text, page numbers from the running
  heads.
- Used for: clusterings compared by the out-of-sample performance of the
  portfolios built on them (abstract, p. 4219); the k-means prototype as the
  equally weighted portfolio of its cluster (eq. (12), p. 4224); hierarchical
  methods cannot adjust after a merge (section 3, p. 4223, credited there to
  Liu et al. 2021).
- Checks: the empirical tables were not read; the paper's ranking of methods is
  not used.

## caiado2026fragmented
- Reference: Caiado, J., & Crato, N. (2026). "Classification and clustering of
  time series with data-driven fragmented statistics." International Journal
  of Data Science and Analytics, 22:166.
- Read: the abstract, sections 2.1 and 3, and the conclusions, from the PDF's
  extracted text, page numbers from the "Page x of 21" heads.
- Used for: the two discrepancies as Euclidean distances between the
  thresholded autocorrelations, and partial autocorrelations, of two series
  (section 3, p. 5); k-means reaching higher accuracy than complete linkage
  with them (conclusions, p. 19). The roadmap's statement that such a distance
  is the wrong one for strata is our inference from its definition.
- Checks: the simulation and application sections were not read.

## vichi2022hmc
- Reference: Vichi, M., Cavicchia, C., & Groenen, P. J. F. (2022).
  "Hierarchical Means Clustering." Journal of Classification, 39, 553-577.
- Read: pp. 553-561 and section 4.2 (p. 566), from the PDF's extracted
  text, page numbers from the running heads.
- Used for: nested partitions fitted by least squares, the loss the sum over
  the hierarchy of the within-cluster deviances (model (4) with constraints
  (5)-(7), p. 560; loss (8), p. 561); a hierarchy launched from a partition
  given in advance, among them one "provided by a categorical variable
  belonging to the dataset", built upward and downward around it (p. 555); the
  method reducing to Ward's at K = n, to bisecting k-means at K = 1 and to
  k-means for one partition (p. 555); the constrained algorithm, k-means, then
  Ward's method upward and bisecting k-means downward (Algorithm 2, p. 566);
  the problem NP-hard, hence several starts (p. 555).
- Checks: the examples of section 5 were not read.

## peterson2018kmh
- Reference: Peterson, A. D., Ghosh, A. P., & Maitra, R. (2018). "Merging
  K-means with hierarchical clustering for identifying general-shaped groups."
  Stat, 7(1), e172. Read as the HHS author manuscript (PMC, 17 January 2019).
- Read: the abstract and sections 2 to 2.2.2 (manuscript pp. 3-5), from the
  PDF's extracted text.
- Used for: k-means with several starts, the smallest within-group sum of
  squares kept (section 2.1.1, p. 4); the two phases, k-means into K0
  homogeneous groups and then hierarchical merging of those groups (section
  2.2, pp. 4-5). Its merge distance (section 2.2.2) is not used.
- Checks: the evaluations of section 3 were not read.

## zhang2024hierarchies
- Reference: Zhang, B., Panagiotelis, A., & Li, H. (2024). "Constructing
  hierarchical time series through clustering: Is there an optimal way for
  forecasting?" arXiv:2404.06064v2 (8 September 2024).
- Read: the abstract, section 2.2, sections 4 to 5.2 and section 7, from the
  PDF's extracted text, page numbers from the footers.
- Used for: twin hierarchies, the structure kept and the bottom series
  permuted at random, 100 of them (section 4.1, pp. 16-17); the natural and
  the best clustered hierarchies not significantly better than many of their
  twins on the tourism and mortality data (sections 4.2 and 4.3, pp. 17-19);
  the same with predefined clusters in simulation, and the conclusion that the
  gain comes from the hierarchy's structure, not the grouping (section 5 and
  section 7, pp. 25-26). The setting is forecast reconciliation; the roadmap
  takes the test, not the finding.
- Checks: section 6 (forecast combination) was not read.

## Sources of the inference phase (phase 5f)

Read for the inference phase on 2026-12-02. Every location below was checked by
the agent writing the phase, in the source itself: the LaTeX source for arXiv
papers that came as source archives (section, theorem and remark numbers from
the source's own counters; no page numbers), and the PDF's extracted text
(`pdftotext -layout`) for the others, with printed page numbers where the PDF
prints them. Claims that live only in figures were not checked (rule 10) and
are not used.

## chen2023supergeo (addition)
- Read: Appendix D, "Inference" (`app_inference.tex`, the fourth appendix in
  `main.tex`'s order), from the LaTeX source of arXiv 2301.12044v1.
- Used for: the paper "does not develop any novel approaches to statistical
  inference in matched pairs design"; it outlines a Student's t approximation
  (from Section 5.2 of the Trimmed Match paper) and a permutation test of the
  sharp null of zero effect for every geo, which "can also be inverted to
  produce a confidence interval, but that would require additional
  assumptions" (Appendix D).
- Checks: none second-hand.

## chen2023supergeo (addition, heterogeneous iROAS)
- Read: section 2.2, "Heterogeneous theta_g" (`model.tex`), section 4 (`evaluation.tex`) and the appendix
  "Additional evaluations" (`app_more_eval.tex`), from the LaTeX source of arXiv 2301.12044v1. The source has no
  printed page numbers; places are named by section and equation label.
- Used for (`hetero_iroas.py`):
  - Assumption "Proportional spend" (label `ass:ideal_model`): a treated geo's spend rises by r times its initial
    spend, r set so the rise totals the budget B; then theta = sum_g theta_g S_g / sum_g S_g (eq.
    `theta_hetero_simplify`).
  - The ratio's error in three terms (eq. `hetero_error`): the coins times the pairs' gaps over B; the treated less
    the control geos' spend-weighted deviations over B; and (1/B) sum_treated (theta_g - theta) dS_g. The last
    averages out when every geo is in (eq. `hetero`) and not when some are excluded ("If some geos are excluded").
  - The half-synthetic evaluation (section 4): heavy-up of each treated geo's test spend by r, response increased
    by theta_g r S_g^test, r set so the total increase is B; RMSE and absolute bias over M = 10000 assignments.
  - The heterogeneous models: theta_g = 1 + c Z_g / (N^-1 sum_g Z_g), c = 0.2 on dataset A and 0.07 on dataset B
    (section 4.2), with the pretest response as Z (section 4); and theta_g = 1 + u_g, u_g uniform on
    [-0.25, 0.25] (appendix, label `sec:other_hetero`).
  - Their result (Table `tab:heterogeneous`): under the size model, Trimmed Match's absolute bias is 0.429 and
    0.507 on the pairs and 0.442 and 0.420 on the supergeos, against 0.040 and 0.140 (pairs) and 0.003 and 0.004
    (supergeos) for the empirical estimator.
- Checks: none second-hand.

## chen2023supergeo (addition, groups of three)
- Read: section 5, "Future work", first item (pp. 18-19 of arXiv 2301.12044v1).
- Used for (`supergeos_per_group`, `one_of_three.py`, `power_one_of_three.py`): "Running experiments on half of the
  entire population is expensive. If the treatment fraction could be reduced, the cost savings would often surpass
  the potential loss in statistical power. This can be achieved, for example, by constructing supergeo triplets,
  quadruplets, etc. and assigning only one supergeo in each group to treatment." The paper gives no objective, solver,
  test or experiment for them; those of `triplets.py`, `one_of_three.py` and `triplet_design.py` are derived there.
- Checks: none second-hand.

## roth2023
- Reference: Roth, J., Sant'Anna, P. H. C., Bilinski, A., & Poe, J. (2023).
  "What's Trending in Difference-in-Differences? A Synthesis of the Recent
  Econometrics Literature." Journal of Econometrics 235(2), 2218-2244.
- Version read: arXiv:2201.01194v3 (sha256
  728e0ae4cc76078dd3db2a3c8848d1d8529cc7fdeff5c89102c9ac996c6673bb), pp. 6-7
  and 29-34 of 58. The journal version was not seen.
- Used for: the remark on pre-trend tests in `docs/pangeo.rst` ("Identifying
  assumptions"). Pp. 30-31: such tests often have low power, and conditioning
  the analysis on passing one adds a distortion of its own (pre-test bias).

## morgan2012
- Reference: Morgan, K. L., & Rubin, D. B. (2012). "Rerandomization to Improve
  Covariate Balance in Experiments." The Annals of Statistics 40(2), 1263-1282.
- Version read: arXiv:1207.5625v1, an electronic reprint of the journal
  article, pp. 1-12 and 15-17; page numbers are the reprint's.
- Used for: the same remark. Section 2.1, p. 4: the rule for refusing a draw is
  fixed beforehand, and the randomization test compares the result only with
  draws that pass it.

## athey2017econometrics
- Reference: Athey, S., & Imbens, G. W. "The Econometrics of Randomized
  Experiments." arXiv:1607.00698v1 (2016).
- Read: sections 4.1, 6.1 and 6.2, and the introduction's recommendation on
  stratification, from the LaTeX source.
- Used for:
  - Under the sharp null of no effect for any unit, the exact distribution of
    any statistic is known from the assignment (section 4.1), for complete
    randomization.
  - In a paired experiment the within-pair variance cannot be estimated; the
    usual variance estimator, eq. (var1) in section 6.2, the variance of the
    pair contrasts over pairs divided by N/2, "is conservative if viewed as an
    estimator of" the average over pairs. Equal pair weights (1/(N/2) each).
  - The authors recommend stratifying with at least two treated and two
    control units per stratum, not pairing (introduction and section 7).
- Checks: none second-hand.

## zhu2025hybrid
- Reference: Zhu, K., Yang, S., & Wang, X. "Enhancing Statistical Validity and
  Power in Hybrid Controlled Trials: A Randomization Inference Approach with
  Conformal Selective Borrowing." arXiv:2410.11713v3 (ICML 2025 template).
- Read: section 2.2, from the LaTeX source.
- Used for: Theorem 2.3 (section 2.2; assumptions share the theorem counter,
  so the two assumptions of section 2.1 are 2.1 and 2.2). Under the sharp null
  the Fisher randomization test's p-value satisfies P(p <= alpha) <= alpha,
  over the distribution of the actual assignment, for any test statistic; with
  distinct values of the statistic, the size is floor(alpha |A|) / |A|. The
  assignment set is "all possible assignments generated by the actual RCT
  design". Units that were not randomized are not permuted ("analyze as you
  randomize").
- Checks: none second-hand.

## ritzwoller2024randomization
- Reference: Ritzwoller, D. M., Romano, J. P., & Shaikh, A. M. "Randomization
  Inference: Theory and Applications." arXiv:2406.09521v2.
- Read: sections 2, 5 and 9.2, from the LaTeX source (theorems and remarks
  numbered within sections).
- Used for:
  - Theorem 2.1 (Hoeffding): under the randomization hypothesis the test has
    exact level alpha.
  - Section 5.1: for any of the randomization schemes considered, matched pairs
    included, a randomization test is exact for the "strong" null that the
    treatment has no effect. Remark 5.1: this presumes no spillovers.
  - Section 5.2: for the "weak" null of zero average effect in matched pairs,
    the randomization test of the unstudentized difference is "generally
    conservative" (superpopulation, many pairs, pairs close in covariates);
    applying it to a studentized statistic restores asymptotic exactness.
  - Remark 5.3: a null E[Y(1) - Y(0)] = theta_0 is tested by replacing Y_i
    with Y_i - theta_0 D_i, and inverting the test gives confidence intervals.
  - Remark 5.4: in the finite-population (design-based) framework these tests
    "will not be exact even asymptotically, though generally are at least
    asymptotically conservative".
  - Remark 9.1: with the t-statistic (eq. tstatart) over clusters and d = 1,
    the inverted confidence regions are intervals. Remark 9.2: Ibragimov and
    Mueller's t(q - 1) test over q cluster estimates has limiting size at most
    alpha when alpha <= .083 and q >= 2, or alpha <= .10 and 2 <= q <= 14.
- Checks: Remark 9.2's result is the paper's report of Ibragimov and Mueller
  (2010) and Bakirov and Szekely (2006); not checked at its origin, and not
  relied on.

## ritzwoller2024randomization (addition, drawn patterns)
- Read: section 2 through Remark 2.1, pp. 5-6 of the PDF of arXiv:2406.09521v2
  (dated February 5, 2025; printed page numbers, the PDF's page is the printed
  one plus 1), on 2026-12-25.
- Used for:
  - Equation (5) (p. 5): the p-value (1/M) sum over g in G of
    I{T(gX) >= T(X)}, which satisfies P{p <= alpha} <= alpha under the
    randomization hypothesis.
  - Remark 2.1 (pp. 5-6): with g_1 the identity and g_2, ..., g_B drawn
    independently and uniformly from G, the values T(g_j X) are exchangeable,
    the construction applies with G replaced by {g_1, ..., g_B}, and "a valid
    p-value may be constructed as in (5) with M replaced by B and the sum is
    just over g_1, ..., g_B".
- What is this study's and not the source's: the level of the test on B draws
  that leave the identity out, (floor(alpha B) + 1) / (B + 1). It is a count
  from the same exchangeability: absent ties the observed statistic's rank
  among the B + 1 values is uniform.
- Checks: the remark names Hemerik and Goeman (2018) and Ramdas et al. (2023)
  for alternatives; neither was read and neither is relied on.

## dechaisemartin2024clustering
- Reference: de Chaisemartin, C., & Ramirez-Cuellar, J. (2024). "At What Level
  Should One Cluster Standard Errors in Paired and Small-Strata Experiments?"
  American Economic Journal: Applied Economics 16(1), pp. 193-212, with its
  Online Appendix.
- Read: pp. 197-200 and 206-207 of the article (printed page numbers), and
  pp. 1-3 and 6-8 of the Online Appendix, a scanned PDF read as page images,
  on 2026-12-25.
- Used for:
  - The setup (pp. 197-198): 2P units in P pairs; a fair coin treats one unit
    of each pair, independently across pairs (Assumption 1); unit g of pair p
    holds n_gp observations; the regressions of the outcome on treatment
    without and with pair fixed effects (equations (1) and (2), p. 198).
  - Assumption 2 (p. 199): n_1p = n_2p = N for every p. Under it both
    regressions return the mean of the pairs' differences in means.
  - Lemma 1 (p. 199). (i) Under Assumptions 1 and 2 the pair-clustered
    variance estimators of the two regressions coincide, and P/(P-1) times
    them has expectation the estimator's variance plus
    sum_p (tau_p - tau)^2 / (P (P-1)). (ii) Under Assumption 2 the
    pair-clustered estimator is twice the unit-clustered estimator of the
    regression with pair fixed effects.
  - Online Appendix, equation (A4) (p. 3): under Assumption 2 the
    pair-clustered estimator is (1/P^2) sum_p (tauhat_p - tauhat)^2.
  - p. 200, and Online Appendix Theorem B.1, point 2 (p. 7; under Assumptions
    1 to 3): with a zero effect in every pair, comparing the t-statistic on
    the unit-clustered estimator with pair fixed effects to 1.96 rejects 16.5
    percent of the time as P grows.
  - Table 1, panel A (p. 207): error rates of nominal 5% t-tests at 81, 40, 30
    and 20 pairs, 0.1709 to 0.1840 unit-clustered with pair fixed effects and
    0.0500 to 0.0572 pair-clustered; and "With fewer than 20 pairs, the PCVE
    becomes downward biased. One may then have to use randomization inference
    tests." (pp. 206-207).
- What is this study's and not the source's: the reading of a PANGEO group as
  the pair and of its half as the unit, and the identity of P/(P-1) times
  (A4) with `se_pair` squared at equal weights.
- Checks: the proof of Lemma 1, point 1, was read (Online Appendix pp. 1-3);
  Theorem B.1's proof (Online Appendix H) was not. Footnote 5 (p. 200)
  compares Lemma 1(i) with Proposition 1 of Imai, King and Nall (2009), which
  was not read and is not relied on. The replication package was not run.

## abadie2022clustering
- Reference: Abadie, A., Athey, S., Imbens, G. W., & Wooldridge, J. M. "When
  Should You Adjust Standard Errors for Clustering?" Version of September 20,
  2022, with its on-line appendix.
- Read: pp. 1-35 (main text), extracted text, printed page numbers.
- Used for:
  - The robust variance "can severely underestimate the variance", and
    clustered standard errors are conservative in general (p. 16, eqs. (6)
    and (7)).
  - With clustered assignment and the whole population observed, "clustering
    becomes relevant, although conventional cluster standard errors can be
    extremely conservative" (p. 30).
  - "If sampling is not clustered, standard errors should be clustered at the
    treatment assignment level" (p. 32).
  - Table 3 (p. 28): in simulations with assignment probabilities that vary
    across clusters (partially clustered assignment), robust standard errors
    cover 0.208 to 0.467 for OLS in three of five designs; cluster standard
    errors cover 0.905 to 1.000.
- Checks: the simulations use partially clustered assignment, not one
  assignment per cluster; the claim is stated for that design only.

## bai2026efficiency
- Reference: Bai, Y., Liu, J., Shaikh, A. M., & Tabord-Meehan, M. "On the
  Efficiency of Highly Stratified Experiments." arXiv:2307.15181v8, 26 Mar
  2026 (dated March 30, 2026).
- Read: sections 2 and 3, extracted text, printed page numbers (one less than
  the PDF page).
- Used for:
  - Assumption 3.1 (p. 8): blocks of a fixed size k, with treatment uniform
    over permutations within each block, independently across blocks.
  - The variance estimator of section 3.1 uses products across adjacent blocks
    when one unit per block is treated; for matched pairs and the ATE it
    "exactly coincides with the estimator defined in equation (28) of Bai et
    al. (2022)" (p. 14). Assumption 3.4 (p. 14): adjacent blocks close in
    covariates.
  - Theorem 3.2 (p. 15): consistency of that estimator under Assumptions 3.1,
    3.2 and 3.4.
- Checks: none second-hand.

## bai2025variance
- Reference: Bai, Y., Huang, X., Romano, J. P., Shaikh, A. M., &
  Tabord-Meehan, M. "A New Design-Based Variance Estimator for Finely
  Stratified Experiments." arXiv:2503.10851v3.
- Read: sections 2 and 3, from the LaTeX source.
- Used for:
  - Assumption 2.1: strata of a fixed size k, ell treated uniformly at random
    in each, independently across strata; the estimand is the finite-population
    average effect with equal unit weights. Remark 2.1: cluster experiments by
    replacing outcomes with cluster totals scaled by the mean cluster size.
  - Theorem 3.1: under its regularity conditions, the interval estimate +-
    z sqrt(V) is asymptotically valid if and only if V is asymptotically
    upward-biased for the variance of the estimate.
  - Theorem 3.2(a): the paired-strata estimator V = (1/m)(tau^2 - kappa) (eq.
    (9)) has bias exactly (1/m^2) sum over pairs of strata of the squared
    difference of their average effects, which is non-negative, under
    Assumption 2.1 alone.
- Checks: none second-hand.

## mukerjee2018finite
- Reference: Mukerjee, R., Dasgupta, T., & Rubin, D. B. (2018). "Using
  Standard Tools From Finite Population Sampling to Improve Causal Inference
  for Complex Experiments." Journal of the American Statistical Association
  113(522), 868-881. doi:10.1080/01621459.2017.1294076.
- Read: pp. 868-881, extracted text, journal page numbers (PDF page minus 866;
  the first PDF page is a cover).
- Used for:
  - Theorem 2 (p. 873): for any admissible matrix Q, the variance of a linear
    unbiased estimator is bounded above by V_Q, which is estimated without bias
    when the joint assignment probabilities it needs are positive.
  - For the cluster assignment of Example 3, "no such Q can be found", so the
    theorem gives no unbiased estimator of the bound (p. 875).
  - With unequal whole-plot sizes "it can be impossible to find a psd
    counterpart of Q_whole-plot" (section 5.1, p. 874).
- Checks: none second-hand.

## kerman2017tbr
- Reference: Kerman, J., Wang, P., & Vaver, J. (2017). "Estimating Ad
  Effectiveness using Geo Experiments in a Time-Based Regression Framework."
  Google, Inc., March 2017 (technical report).
- Read: pp. 1-22, extracted text.
- Used for: under exponential baseline growth, TBR's intervals "are too short
  throughout" (p. 21, with Figure 10). The model is a regression of the
  treatment series on the control series over the pretest period with i.i.d.
  errors (eq. (1), p. 4).
- Checks: coverage values in Figure 10 are read from a chart and not used.

## ye2026meridian
- Reference: Ye, S., Sinn, F., Li, Y., & Jiao, Y. (2026). "Meridian GeoX: An
  Open-Source Framework for Precision and Efficiency in Geo Experiments."
  Google, dated 2026-09-01 (white paper).
- Read: pp. 1-15, extracted text.
- Used for: on A/A runs, "At a 5% nominal level, the t-test performs worst,
  showing over 10x observed FPRs than expected", and random placebo inference
  "fails to maintain reliable control for individual studies" (p. 12).
- Checks: the statement that the design-aware placebo's median false-positive
  rate lands on the nominal line was not found in the extracted text (it may
  be in Figure 11) and is not used.

## ferrari2026switchback
- Reference: Ferrari-Ortiz, Orellana-Montini, Abbiasov, Garkavenko, & Lit.
  "Cluster-Level Experiments using Temporal Switchback Designs: Precision
  Gains in Pricing A/B Tests at LATAM Airlines." arXiv:2603.04252v1, 4 Mar
  2026.
- Read: the full PDF, extracted text (no printed page numbers).
- Used for: Table 1 (PDF page 7): with cluster-robust standard errors, daily
  switchback designs reject a true null 8.2% of the time at 2 weeks on the
  baseline and more-shocks synthetic datasets.
- Checks: none second-hand.

## li2022adid
- Reference: Li, K. T., & Van den Bulte, C. (2022). "Augmented
  Difference-in-Differences." Marketing Science, Articles in Advance, pp.
  1-22, published online 13 October 2022. doi:10.1287/mksc.2022.1406.
- Read: pp. 1-22 of the article (page images); the e-companion (Web
  Appendices C and E) was not read.
- Used for: Proposition 3.1 (p. 6), the normal limit of
  sqrt(T2)(estimate - ATT) / sqrt(Sigma) under Assumption C1, and the interval
  (3.4); the advice that "When T1 and T2 are small, we suggest using the
  t_{T1-2} distribution", with T1 - 2 the pre-period count minus the two
  parameters (p. 7); Appendix A.1 (p. 21), Sigma = Sigma1 + Sigma2 with
  Sigma1-hat = (T2/T1) B V-hat B, V-hat a Bartlett-type sum of e_s e_t x_s x_t'
  over |s - t| <= l1 = O(T1^(1/4)), and Sigma2-hat the residuals' long-run
  variance over |s - t| <= l2; the coverage plots of section 4.3 (Figure 3, p.
  12: T1 = 80, T2 = 20, 100,000 runs, units not chosen on the data).
- Checks: Assumption C1 and the small-sample simulations of Web Appendix E.4
  are cited by the article and were not read. Nothing in the article covers a
  treated and control series chosen on the same pre-period the regression is
  fitted on; that case is measured in adid_rca.py.

## tiwari2026network and lin2024dpci (read, not used)
- Tiwari, S., & Basu, P. "Randomization tests for model specification in
  causal inference under network interference." arXiv:2608.22890v1. A test of
  an exposure mapping under network interference; nothing on matched or
  clustered designs, few groups or panel outcomes.
- Lin, S., Bun, M., Gaboardi, M., Kolaczyk, E. D., & Smith, A. (2024).
  "Differentially private confidence intervals for proportions under
  stratified random sampling." Electronic Journal of Statistics 18,
  1455-1494. doi:10.1214/24-EJS2234. Survey proportions with differential
  privacy; strata with many units and fixed weights.
- Both were read for the inference phase and found off-topic for it.

## yang2025deluxing
- Reference: Yang, Y. (2025). "DeLuxing: Deep Lagrangian Underestimate Fixing
  for Column-Generation-Based Exact Methods." Operations Research 73(3),
  1184-1207. doi:10.1287/opre.2023.0398.
- Read: sections 3.2 to 4.2 (pp. 1189-1192) and the abstract, from the PDF's
  extracted text; page numbers from the printed headers.
- Used for: Lemma 1 (p. 1191, Proposition 4 of Yang 2023), that
  sum_{r: reduced cost > gap/k} x_r <= k - 1 is valid for the enumerated
  set-partitioning formulation; Proposition 1 (p. 1191), that a dual vector
  feasible over the columns with reduced cost at most gap/2 bounds every
  column above gap/2 through c_j + <b - a_j, y>; Proposition 2 (pp.
  1191-1192), the same for a column below gap/2 with the correction over the
  compatible columns above it; the share of columns at most gap/2, "mostly
  less than 15%" (p. 1190). Measured for PANGEO's node bound in phase 5g,
  item 6 (`rlt_ipm/node_lp.py`).
- Checks: Lemma 1 is cited from Yang (2023), Proposition 4, which was not
  read. The proof of
  Proposition 1 on p. 1191 rests on Lemma 1 and LP weak duality and was
  checked as written.

## yamagishi2026dualpath (read, not used)
- Yamagishi, P. M. F., Fampa, M., & Lee, J. "The dual-path fixing strategy and
  its application to the set-covering problem." arXiv:2601.20977v2. Theorem 1
  (pp. 2-3): any dual-feasible point, not only the optimal one, fixes
  variables against an incumbent, so every iterate of a dual simplex can be
  used (section 2.3, p. 3); on set covering it fixed at most 1.4% more
  variables than reduced-cost fixing (p. 7). It would set when a node's dual
  simplex can stop; with the node LP measured not to help (phase 5g, item 6),
  it was not used.

## liu2019lpbundle
- Reference: Liu, S. (2019). "A simple version of bundle method with linear
  programming." Computational Optimization and Applications 72, 391-412.
- Read: in full, from the PDF's extracted text; pages from the printed
  headers. The arXiv LaTeX (1502.01787v2, Liu and Eberhard, "A version of
  bundle method with linear programming") was read only to decode formulas; it
  is a different version and is not cited.
- Used for: the box trust-region master solved as an LP (eq. 14, p. 397), the
  serious-step test (Algorithm 1, p. 398), "no cutting-planes can be deleted"
  after a null step (Remark 1(i), p. 397). The template for
  `rlt_ipm/rlt_bundle_box.py`.
- Checks: the p = 1 trust region "is equivalent to 2^n linear constraints"
  (p. 406); the extracted text drops the superscript and reads "2n", and the
  PDF was read by eye.

## frangioni1999mmcf
- Reference: Frangioni, A., & Gallo, G. (1999). "A bundle type dual-ascent
  approach to linear multicommodity min-cost flow problems." INFORMS Journal
  on Computing 11(4), 370-393.
- Read: in full, the published text; pages from the printed folios. The
  preprint in the same upload was not used.
- Used for: Lagrangean functions of LPs "are qualitatively different" and want
  m2 near 3, not 0.9 (p. 372); the multiplier count in its tables, at most
  4,672 (column b, Table XII, p. 384), on LPs up to 2.4e5 variables; the code
  "does not appear to be a good choice for problems with a small number of
  commodities, unless the instances are very large" (p. 391).

## frangioni2014easy
- Reference: Frangioni, A., & Gorgone, E. (2014). "Bundle methods for
  sum-functions with 'easy' components: applications to multicommodity network
  design." Mathematical Programming 145, 133-161.
- Read: in full; pages from the running headers, tables from the rendered
  PDF.
- Used for: an "easy" component is held exactly in the master, "a stabilized
  partial Dantzig-Wolfe decomposition" (p. 133); the expected "tipping point"
  past which disaggregation costs more than it gains (p. 156); linear
  stabilisation costs "a considerable decrease in the convergence speed"
  (p. 159). Its tests hold one compact easy set exactly, not many small
  blocks.

## frangioni2020chapter
- Reference: Frangioni, A. (2020). "Standard bundle methods: untrusted models
  and duality." In A. M. Bagirov et al. (eds.), Numerical Nonsmooth
  Optimization, Springer, pp. 61-116. doi:10.1007/978-3-030-34910-3_3.
- Read: in full; pages from the running headers. The editor list was not
  checked beyond "Bagirov et al."
- Used for: when the subproblems are "easy but 'many', the cost of the
  disaggregate MP can become by far the computational bottleneck" (p. 99).

## Bundle readings (read, not used)
- Crainic, T. G., Frangioni, A., & Gendron, B. (2001). Discrete Applied
  Mathematics 112, 73-99: disaggregated proximal bundle on two network-design
  Lagrangians; "bundle methods appear superior to subgradient approaches"
  (p. 97), on relaxations with the integrality property.
- Kim, K., Petra, C. G., & Zavala, V. M., "An asynchronous
  bundle-trust-region method for dual decomposition of stochastic
  mixed-integer programming", preprint ANL/MCS-8046-0917: one cut set per
  block (eq. 5, p. 3); the gain "will not be as evident" when the subproblems
  are LPs (p. 24).
- Frangioni, A. (2005). Annals of Operations Research 139, 163-193: the
  cutting-plane method on the Lagrangian dual is column generation on the
  convexified problem (p. 172).
- van Ackooij, W., & Frangioni, A. (2018). SIAM J. Optim. 28(1), 379-410:
  incremental bundle with upper models; no experiments (p. 408).
- de Oliveira, W., & Solodov, M. (2016). Math. Program. 156, 125-159: doubly
  stabilised (proximal and level) bundle; tested on problems with one oracle,
  not on sums of many blocks.
- Kadri, Koné, & Gendron (2022), Comput. Oper. Res. 142, 105720, and Okur,
  Karsu, & Solyalı (2025), Comput. Oper. Res. 183, 107186: applied Lagrangian
  bundles; the second dropped its bundle for subgradient steps, "As
  convergence took significantly long in the Bundle Method" (p. 9).
- Liang, J., arXiv:2412.00585 (LaTeX, revision of September 24, 2025):
  complexity of a primal-dual proximal bundle; one 100 x 100 matrix game.


## hillebrand2026subspace
- Reference: Hillebrand, J., Höckendorff, J., Kusche, J., Luo, K., Röglin, H.,
  Schmidt, M., Sohler, C., & Uebbing, B. "Connected Subspace Clustering:
  Hardness, a Scalable Heuristic, and an Application to Sea Level Geodesy."
  arXiv:2608.14215v1.
- Read: the LaTeX source of v1 (abstract, sections 1 to 3, and the summary of
  the experiments in section 4); the rendered PDF was not read, so section
  numbers come from the source's `\section` order and no statement is cited
  by number.
- Used for: the objective, the sum of squared distances of the points to
  their cluster's best-fit affine subspace of dimension m', that subspace
  being the cluster's mean plus the top m' singular vectors of its centred
  points (section 2, before the definition of connected m'-subspace
  k-clustering), here without the connectivity graph; and the Lloyd-style
  alternation of subspace fits and assignments, stopped after a fixed number
  of iterations or when the assignments no longer change (section 3.1,
  Algorithm 1). `strata_subspace.ksub` replaces the nearest-subspace step with
  an assignment over size slots, so the strata keep their sizes.
- Checks: the hardness result (section 2: for m' = 0, NP-hard to approximate
  within Omega(|V'|^(1/2 - epsilon)) on grid graphs with holes) concerns the
  connected problem and is not used. The experiments' claim that the
  IterMerge repair attains the lowest final objective in 118 of 160
  configurations (73.75%, section 4) concerns connectivity repair and is not
  used.

## busing_recoverable
- Reference: Büsing, C. "Recoverable Robustness in Combinatorial
  Optimization." Doctoral dissertation, Technische Universität Berlin. A
  bookseller lists an edition by Cuvillier Verlag, 2011, ISBN 9783869557717,
  marked out of print. PANGEO_ROADMAP.md's phase 8 dated the dissertation 2010;
  reference lists found on 2026-12-06 give 2011. The date is not settled here.
- Read: nothing. No open copy was found on 2026-12-06, and the book edition is
  out of print.
- Used for: nothing in this study's outputs. Phase 8 (`lost_markets.py`)
  describes its repairs by their construction: drop every group holding a lost
  market; or take the lost markets out of their groups, dropping a group with
  an empty half; or choose between the two per group.
- Checks: failed for want of the source. Phase 8's earlier text attributed to
  the dissertation:
  - exact subset recovery to chapter 4;
  - k-distance recovery to chapter 2;
  - scenario sets of at most Γ failures to sections 2.4, 3.4 and 4.4;
  - extended cover inequalities for a recoverable robust knapsack to chapter 5;
  - the list of problems the dissertation solves (knapsack, shortest path,
    minimum cut, matroid bases, disjoint hitting set).
  None of these locations was checked, and none is cited.

## Sources of the national interval (phase 6b)

Read on 2026-12-06 to find a published basis for the national Trimmed Match
interval (`pangeo_helpers/strata_effects.py`). arXiv papers were read from their
LaTeX source (section, equation and theorem numbers from the source's counters;
no page numbers); the others from the PDF's extracted text (`pdftotext
-layout`), with printed page numbers. Claims that live only in figures were not
checked (rule 10) and are not used.

## wang2024hajek
- Reference: Wang, X., and Hansen, B. B. "Robust Design-Based Estimation and
  Inference for Stratified Randomized Trials with Varying Cluster Sizes."
  arXiv 2406.10473v4.
- Read: sections 3, 4 and 7 of `ms.tex`.
- Used for:
  - The Hájek (ratio) estimator's variance estimated by aggregating the
    strata's variance estimates with squared weights,
    W^-2 sum_b n_b^2 nu_b (section 4.2, eq. (12)). Asymptotically
    conservative as the number of strata grows, under the regularity
    conditions of the supplement, with equality when every unit's effect is
    the same (Theorem 2); the supplement gives the parallel result for a fixed
    number of growing strata (section 4.4). `strata_effects` aggregates the
    strata's squared standard errors with squared spend shares the same way.
  - A Wald interval with the variance evaluated at the estimate under-covers
    when the number of clusters is moderate, also with an n - 2 degrees of
    freedom adjustment; inverting a score-type test whose variance is
    evaluated under the null improves coverage (section 4.3). This is the
    reason `stratum_std_error` reads se_r off Chen and Au's inverted interval
    and not from a standard error at the estimate.
- Checks: the remarks on Satterthwaite-type degrees of freedom (McCaffrey and
  Bell 2002; Imbens and Kolesár 2016; Pustejovsky and Tipton 2017) in
  section 7 are commented out of the source, so they are not in the paper;
  the paper uses the normal approximation throughout. Not used.

## chen2022trimmed
- Reference: Chen, A., and Au, T. C. "Robust causal inference for incremental
  return on ad spend with randomized paired geo experiments." The Annals of
  Applied Statistics 16(1), 1-20 (2022). doi:10.1214/21-AOAS1493.
- Read: section 3, Assumption 0 (p. 5), Table 1 and Proposition 2 with its
  proof (pp. 6-7), from the PDF's extracted text.
- Used for: the pair's spend difference is X_i = (S_i1 - S_i2) A_i (Table 1,
  p. 6), so it moves with the coin A_i; Assumption 0 makes the uninfluenced
  responses Z_ij nonrandom (p. 5, used in the proof on p. 7), not the spend.
- Checks: a draft answer during phase 6b said Chen and Au hold spend fixed.
  Table 1 and the proof of Proposition 2 show they do not. The national
  interval's conditioning on the delivered spend is mlsynth's choice, and the
  docs say so.

## Phase 6b readings (read, not used)
None of these gives an interval for a spend-weighted sum of trimmed estimates
across strata.
- Heng, S., Huang, Y., and Kang, H. "A Non-Bipartite Matching Framework for
  Difference-in-Differences with General Treatment Types." arXiv
  2511.21973v1. Its estimand is a mean of per-pair DiD ratios with a
  design-based normal interval; no trimming, no strata.
- Freidling, T. "Randomization Inference with Concentration Inequalities."
  arXiv 2609.18586v1. Its stratified section writes the estimate as
  sum_j s_j tau_j with variance estimate sum_j s_j^2 V_j for fixed size weights
  and points to Ding (2024, ch. 5.3), which was not read; its intervals are
  Hoeffding and Bernstein bounds for a difference in means.
- Bai, Y., Romano, J. P., and Shaikh, A. M. "Inference in Experiments with
  Matched Pairs." BFI Working Paper 2019-63, SSRN 3379977 (April 2019). One
  difference in means; the usual paired t-test is conservative under a
  matched-pairs design (abstract). No combination across strata. Read in full
  for phase 5b, in its cemmap version: `bai2019matched` below.
- Mehrotra, D. V., Lu, X., and Li, X. "Rank-Based Analyses of Stratified
  Experiments: Alternatives to the van Elteren Test." The American
  Statistician 64(2), 121-130 (2010). Tests of no effect in any stratum; an
  overall shift is proposed only without treatment by stratum interaction, by
  inverting a stratified test, with its properties left to future work
  (section 5, pp. 128-129).
- Jin, Y. "When Does Inexact Matching Ensure Balance and Inference without
  Adjustment?" arXiv 2610.10873v1. Observational matching; no strata.
- Zhang, S., Ma, W., and Xin, J. "Two-Stage Randomization with a Learned
  Balancing Score: Efficiency and Robust Inference." arXiv 2611.36996v1.
  Pools its two stages by inverse-variance weights, which assumes one effect.
- Azriel, D., Krieger, A. M., and Kapelner, A. "The optimality of blocking
  designs in equally and unequally allocated randomized experiments with
  general response." Journal of Causal Inference 14(1), 20230053 (2026).
  Design only.
- Yamin, K., Kennedy, E., and Wilder, B. "Dependent Randomized Rounding for
  Budget Constrained Experimental Design." arXiv 2506.12677v1. Design only.
- Athey, S., Bickel, P. J., Chen, A., Imbens, G. W., and Pollmann, M.
  "Semi-parametric estimation of treatment effects in randomised
  experiments." JRSS B 85(5), 1615-1638 (2023). Completely randomised
  experiments; analytic or m-out-of-n bootstrap intervals at n = 20,000. No
  pairs, strata or spend ratios.
- Johnson, G. A. "Inferno: A guide to field experiments in online display
  advertising." SSRN 3581396 (version of July 18, 2022). A survey; its
  region-level section cites Trimmed Match and says nothing on combining
  regional estimates.
- Ma, W., Wu, Z., and Zhang, Z. "Integrating Heterogeneous Information in
  Randomized Experiments: A Unified Calibration Framework." arXiv
  2603.07055v1. Covariate adjustment under covariate-adaptive randomization;
  no trimmed or ratio estimators.
- Welch-Satterthwaite: the original papers (Satterthwaite 1946; Welch 1947)
  were not read; the docs give the approximation by its formula and do not
  cite them.

## Sources of phase 5b (adjusted inference for pairs)

Read on 2026-12-07 for the inference half of phase 5b. The PDF was read as
rendered page images (tables included, no text extraction), with printed page
numbers.

## bai2019matched
- Reference: Bai, Y., Romano, J. P., & Shaikh, A. M. "Inference in Experiments
  with Matched Pairs." cemmap working paper CWP19/19, The Institute for Fiscal
  Studies and Department of Economics, UCL; the paper is dated April 23, 2019.
  The same paper as the BFI working paper under the phase 6b readings. The
  published version (Journal of the American Statistical Association) was not
  read, and its numbering differs: Bai, Liu, Shaikh and Tabord-Meehan (p. 14)
  call the adjusted variance "equation (28) of Bai et al. (2022)"
  (`bai2026efficiency`), where this version numbers it (20).
- Read: printed pp. 1-16 (sections 1 to 5 and Tables 1 to 3; the PDF page
  number minus two). The appendix, with the proofs and Lemmas 6.3 to 6.5, was
  not read.
- Used for:
  - Setup (section 2, pp. 2-4): 2n units drawn i.i.d.; pairs {pi(2j - 1),
    pi(2j)}, j = 1..n. Assumption 2.1 (pp. 2-3): 0 < E[Var[Y(d) | X]],
    E[Y(d)^2] finite, and E[Y(d) | X = x] and E[Y(d)^2 | X = x] Lipschitz.
    Assumption 2.2 (p. 3): given the covariates, the pairs' assignments are
    i.i.d. and uniform over {(0, 1), (1, 0)}. Assumption 2.3 (p. 3): (1/n)
    sum_j |X_pi(2j) - X_pi(2j-1)|^r -> 0 in probability for r = 1, 2.
    Assumption 2.4 (pp. 3-4): the same, squared, for the units of consecutive
    pairs 2j - 1 and 2j ("pairing the pairs").
  - Theorem 3.1 (p. 5): the two-sample t-test (eq. (9)) has limiting rejection
    probability under the null at most alpha, strictly less unless
    E[Y(1) + Y(0)] = E[Y(1) + Y(0) | X] with probability one (eq. (12)).
  - Theorem 3.2 (pp. 6-7): the matched-pairs t-test (eq. (14)) likewise,
    strictly less unless E[Y(1) - Y(0)] = E[Y(1) - Y(0) | X] with probability
    one (eq. (17)); Remark 3.3 (p. 7): (17) holds whenever the effect
    Y(1) - Y(0) is constant. Remark 3.5 (p. 7): OLS on treatment and pair
    fixed effects gives the difference in means, and its
    heteroskedasticity-consistent variance is the matched-pairs one.
  - Eq. (19) (p. 8): sqrt(n)(Delta_hat - Delta(Q)) -> N(0, nu^2) with
    nu^2 = Var[Y(1)] + Var[Y(0)] - (1/2) E[((E[Y(1) | X] - E[Y(1)]) +
    (E[Y(0) | X] - E[Y(0)]))^2], stated in the text as the content of their
    Lemma 6.4 (appendix, not read).
  - Eqs. (20)-(22) (p. 8): nu_hat^2 = tau_hat^2 - (lambda_hat^2 +
    Delta_hat^2) / 2, tau_hat^2 = (1/n) sum_j (Y_pi(2j) - Y_pi(2j-1))^2,
    lambda_hat^2 = (2/n) sum_{j <= floor(n/2)} (Y_pi(4j-3) - Y_pi(4j-2))
    (Y_pi(4j-1) - Y_pi(4j)) (D_pi(4j-3) - D_pi(4j-2)) (D_pi(4j-1) -
    D_pi(4j)). With d_j pair j's treated outcome minus its control outcome,
    tau_hat^2 = mean_j d_j^2 and lambda_hat^2 = (2/n) sum_j d_{2j-1} d_{2j}.
  - Theorem 3.3 (p. 8): under Assumption 2.1 and Assumptions 2.2-2.4,
    sqrt(n)(Delta_hat - Delta(Q)) / nu_hat -> N(0, 1), so the adjusted t-test
    (eqs. (23)-(24)) has limiting rejection probability alpha under the null.
  - Remark 3.7 (p. 9): a second consistent estimator of nu^2 (eq. (27)).
  - Section 3.4 (pp. 9-11): randomization tests that permute treatment within
    pairs (eqs. (28)-(29)). Remark 3.8 (p. 10): the identity and B - 1 drawn
    permutations may replace the full group. Theorem 3.4 (p. 10): with any
    statistic, the test has level alpha in finite samples for the null that
    Y(1) | X and Y(0) | X have one distribution (eq. (30)). Theorem 3.5
    (pp. 10-11): with the statistic |T_adj| (eq. (24) at Delta_0 = 0), the
    test has limiting rejection probability alpha under Delta(Q) = 0, under
    Assumption 2.1 and Assumptions 2.2-2.4. Remark 3.10 (p. 11): a null
    Delta_0 by Y - D Delta_0. Remark 3.11 (p. 11): with |sqrt(n) Delta_hat|,
    or studentized by eq. (27)'s estimator, the test behaves like the
    matched-pairs t-test: limiting rejection probability at most alpha, and
    below it unless (17) holds.
  - Theorem 4.1 (pp. 11-12): with a scalar X and E[X^2] finite, pairing
    neighbours in sorted order of X satisfies Assumptions 2.3-2.4. Theorems
    4.2-4.3 (p. 12): with X in [0, 1]^k, a pairing that minimizes (1/n) sum_j
    |X_pi(2j-1) - X_pi(2j)| satisfies 2.3, and re-ordering its pairs by a
    pairing of their midpoints (eqs. (36)-(38)) adds 2.4.
  - Section 5 (pp. 13-15) and Tables 1 and 3 (p. 16): Models 1-9 (p. 13),
    n = 100, alpha = 0.05, 10^4 replications, B = 1000; in their simulations
    the adjusted t-test is the most powerful of the tests considered, and
    the adjusted randomization test nearly as powerful (p. 15). Tables 1 and
    3 give Models 1-6 the same settings (gamma = 1, sigma_1 = 1) and differ
    only in Models 7-9's, so for Models 1-6 they are two runs of one design.
    Table 1's Models 1-6 are reproduced in `inference_brs.py`; Table 3's
    rows for them are the paper's second run in the roadmap (phase 5b).
- Checks: none second-hand. Every Table 1 value for Models 1-6 used in
  `inference_brs.py`, and the Table 3 values quoted in the roadmap, were
  checked digit by digit against p. 16, as were the definitions of Models
  1-6 (p. 13) against `inference_brs.potential_outcomes`.

Read on 2026-12-08 for the design half of phase 5b and the pairs path's
citations: the published PDF as rendered page images for the theorem
statements and Table 2, and from its extracted text elsewhere; the online
appendix from its extracted text. Page numbers are the journal's printed ones
(the PDF page plus 3910) and the appendix's own.

## bai2022optimality
- Reference: Bai, Y. "Optimality of Matched-Pair Designs in Randomized
  Controlled Trials." American Economic Review 112(12) (2022) 3911-3940, the
  published version; and its online appendix, "Appendix to 'Optimality of
  Matched-Pair Designs in Randomized Controlled Trials' (For Online
  Publication)", dated October 12, 2022, 45 pages. Both uploaded by the
  study's author, with the replication package (openICPSR 171321, version 2).
  The appendix numbers the main text's results by section (its "Lemma II.2"
  is the published Lemma 2); this study cites the published numbering, and
  the appendix's own results (Lemma B.1) by the appendix's.
- Read: sections I and II in full (pp. 3914-3921), section III (pp.
  3921-3923), section V with Tables 1 and 2 (pp. 3929-3936), and the first
  paragraphs of section VI (p. 3936); in the appendix, Lemma B.1 and its proof
  (p. 6). Section IV (the asymptotic theory) was read only for the
  consistency requirement it states.
- Used for:
  - Setup (p. 3914): ((Y_i(1), Y_i(0), X_i) : 1 <= i <= 2n) i.i.d., the
    sample size even "for ease of exposition". Assumption 1: given the
    covariates, independently across strata, n_s tau_s units of stratum s are
    treated uniformly at random, with tau_s = 1/2. The estimator is the
    difference in means (p. 3915).
  - The index g(x) = E[Y_i(1) + Y_i(0) | X_i = x] (eq. 2, p. 3915) and the
    MSE conditional on the covariates (eq. 3, p. 3916). Lemma 1 (p. 3917):
    minimizing it is minimizing the variance of the ex post bias. Lemma 2 (p.
    3918): any stratification is a convex combination of matched-pair
    designs. For a matched-pair design that variance is (1/(4n^2)) sum over
    pairs of (g_a - g_b)^2, minimized over pairings by pairing neighbours in
    the order of g (p. 3919, by Lemma B.1, "a simple consequence of the
    Hardy-Littlewood-Polya rearrangement inequality"); so no stratification
    does better (p. 3919).
  - Theorem 1 (p. 3920): under Assumption 1, ordering the units by g_i and
    pairing adjacent units minimizes the MSE (3). Remark 1: the design does
    not depend on the conditional variances. Remark 2: with treated fraction
    l/k, order by E[Y(1)|X]/tau + E[Y(0)|X]/(1 - tau) and form strata of k.
  - Theorem 2 (p. 3921): with X_i univariate and g monotonic in x, the
    optimal design pairs adjacent units in the order of X_i.
  - Eq. (9) (p. 3922): if the conditional ATEs are homogeneous, the order of
    g_i is that of E[Y_i(0) | X_i], which a nonparametric regression on
    observational data from the same population (a previous cohort) can
    estimate; the estimator has to be consistent in the sense of Assumption 4
    and Theorem 5.
  - Section III.D (p. 3923) and p. 3929: matched sets of four (pair the
    units, then pair the pairs by their midpoints, as in Bai, Romano and
    Shaikh, section 4); with several covariates the units in a pair are not
    close enough for the asymptotics.
  - Section V (pp. 3929-3936): ten RCTs from AEJ: Applied, assigned to units
    (the 11 papers that assign clusters excluded, p. 3929). Table 2 (p. 3933)
    reports the average over papers and models, [min, max], of the MSE's
    ratio to no stratification and the size in percent of the adjusted t-test
    at 5%: MP X (Mahalanobis pairs on all covariates) 0.549 and 2.267, MS X
    (sets of four) 0.695 and 5.148, MP base (pairs on the baseline outcome)
    0.762 and 4.771, None-reg (no stratification, regression adjusted) 0.948.
    P. 3934: "most of the gains in precision from matching according to the
    covariates cannot be retrieved by controlling for the same covariates via
    ex post regression adjustment." Section V.C (pp. 3935-3936): in Abel et
    al. (2019), stratifying on the primary outcome's baseline left the
    secondary outcome's MSE close to one stratum's; pairs on both baselines
    gave the least MSE, sets of four on both the next.
  - Appendix Lemma B.1 (p. 6): for x_1 <= ... <= x_2m and any permutation,
    the sum over pairs of x_pi(2k-1) x_pi(2k) is at most the sum of x_(2k-1)
    x_2k, proved by interchanging two indices at a time; the sum of squared
    differences within pairs is therefore least for neighbours in sorted
    order.
- Not used: Theorems 3 to 5 beyond the consistency requirement, the
  penalized design (eq. 10), the replication package's code (not run).
- Checks: none second-hand. Every statement the roadmap (phase 5b and phase
  5d), `pairs.py`'s module docstring, `exclusion.py`, `prognostic.py`'s module
  docstring, the README's section "Pairs on a prognostic index" and the docs
  page cite from this paper was checked against the pages above; see the
  roadmap's phase 5b for the one citation corrected.

## Sources of phase 5c (choosing the partitions a design blocks on)

Read on 2026-12-07 for phase 5c: the first from the uploaded PDF's extracted
text, with the PDF's page numbers; the second from its arXiv LaTeX source,
which has no page numbers.

## anand2015partitioning
- Reference: Anand, A., and Talbot, J. "Automatic Selection of Partitioning
  Variables for Small Multiple Displays." IEEE Transactions on Visualization
  and Computer Graphics. The version read is the manuscript (p. 1: received
  31 Mar. 2015, accepted 1 Aug. 2015, current version 25 Oct. 2015), 9 pages,
  its acknowledgements blinded for review. The published volume, issue and
  pages were not read.
- Read: pp. 1-9.
- Used for:
  - p. 4: z_i = (X_i - mu_i) / s_i, with mu_i and s_i the mean and standard
    deviation of the cognostic over repeated random permutations of the
    partition; the display's score is the largest |z_i|. The likelihood of a
    cognostic is bounded by Chebyshev's inequality, "a very conservative
    bound", so minimizing it maximizes |z_i|.
  - Section 5, Discussion and Future Work (pp. 7-8): continuous variables are
    binned after permuting, with the equal-count binning of section 3's
    example (p. 7); two discrete variables combine by crossing or nesting
    their levels (p. 7); sequences of partitionings, where a choice "would be
    conditional on the other previously used variables, as in model selection
    methods" (p. 7); no correction for "possible correlation between the
    patterns in the input visualization and partitioning variables", so a
    display can show a pattern "already clearly visible in the original plot"
    (p. 7); ridge or lasso regression "can downweight highly correlated
    variables", and the approach "would be improved by incorporating similar
    behavior" (p. 7); the Chebyshev bound "very conservative" (p. 7);
    averaging the z-scores as the alternative to the maximum, with "more
    exploration is needed" (p. 8).
- Not used: scagnostics and the paper's examples. The study's statistic has a
  closed-form permutation mean and variance (`covsel.level_moments`), so the
  paper's estimates of mu_i and s_i from the permutations are not needed, and
  its Chebyshev bound is replaced by each summary's permutation p-value.

## chen2021tmd
- Reference: Chen, A., Longfils, M., and Remy, N. "Trimmed Match Design for
  Randomized Paired Geo Experiments." arXiv:2105.07060, read from its LaTeX
  source.
- Read: section 1's paragraph on cross validation and its statement of the
  hypotheses, and section 4.2 (Power analysis with cross validation) in full,
  its RMSE-evaluation algorithm included.
- Used for: section 1 splits the pretest data "into two non-overlapping time
  periods, where one is used for constructing matched pairs and the other for
  power analysis. If the same data is used for both pairing and power
  analysis, it can lead to overestimating the power of the design due to
  overfitting." Section 4.2 evaluates a design on a period T_e that does not
  overlap the pairing period T_p: "if the pairing data during T_p is reused
  for the RMSE evaluation, RMSE may be under-estimated". The phase 5c
  held-out check (`covsel.checked_blocks`) judges a blocked design against
  the outcome-only one in the same way.
- Also used for (phase 5, Trimmed Match's test, `power_trimmed.py`): section 1
  states the hypotheses as H_0: theta = 0 against H_1: theta >= theta_0, with
  theta_0 the minimum detectable iROAS. Section 4.2 takes the estimate as
  normal with standard deviation the simulated RMSE and gives
  theta_0 = RMSE (q_{1-alpha} + q_beta), q_x the 100x% normal quantile. The
  remark after it evaluates the power directly as the share of simulated
  estimates under H_1 at theta_0 that exceed q, the 100(1 - alpha)% quantile
  of the estimate under H_0, approximated by the simulated estimates'
  empirical quantile, and states that with the trim rate set to 0 the
  procedure is the standard permutation test. The roadmap's note cites both,
  the remark as the calibrated alternative to the reported interval's test.

## trimmedmatch2023code
- Reference: google/trimmed_match (GitHub), commit
  0be855234ee3a589eaddc8b945e2a0d924ad8791 (2023-06-01), read from a clone at
  that commit.
- Read: `trimmed_match/design/trimmed_match_design.py`: the constants
  `_MIN_NUM_PAIRS = 10` and `_SPEND_TOLERANCE = 1e-10` (lines 61, 63), the
  default matching weights (response 1.0, spend 0.01; lines 118-119),
  `create_geo_pairs` (lines 196-256) and `report_candidate_designs` (lines
  305-466); `trimmed_match/design/util.py`, `create_output_table` (lines
  397-468).
- Used for (phase 5, `exclusion_cv.py`, README "Choosing the count"): the
  rule that chooses how many pairs to drop. `create_geo_pairs` ranks the geos
  on the weighted share of each matching metric, pairs consecutive geos, orders
  the pairs by weighted distance, largest first, and forms the nested pairings
  that drop the first x pairs for x from 0. With `use_cross_validation=True`
  (the default) the metrics are summed over the design window only, without
  the evaluation window; with False, over both. `report_candidate_designs`
  skips pairings with fewer than `_MIN_NUM_PAIRS` pairs, and pairings whose
  evaluation-window spend is below `_SPEND_TOLERANCE` (with a warning), and
  reports `rmse_cost_adjusted = rmse / (experiment_spend / total_spend)`,
  `total_spend` taken over every geo in the evaluation period.
  `create_output_table` takes, per budget, the row of least
  `rmse_cost_adjusted` by `idxmin`, the first among ties in the order of the
  pairings.
- Not used: the simulated RMSE of the Trimmed Match estimator
  (`matched_pairs_rmse.py`); the study scores each design by the ratio
  estimator's closed form instead.
- Checks: none second-hand.

## lai2019cities
- Reference: Lai, Y., & Dzombak, D. A. (2019). "Compiled historical daily
  temperature and precipitation data for selected 210 U.S. cities." Carnegie
  Mellon University, KiltHub. Dataset, version 6, CC0.
  doi:10.1184/R1/7890488.v6.
- Read: the version 6 record from KiltHub's own API
  (`api.figshare.com/v2/articles/7890488/versions/6`: title, authors, licence,
  description, and each file's name, size and MD5), and the version 6 files
  themselves (212: `city_info.csv`, `README.txt` and one CSV per city). Each
  downloaded file's MD5 equals the record's (`computed_md5`, or `supplied_md5`
  for the six files with no computed value). doi.org resolves the versioned
  DOI to the version 6 page. The files run to 2023-12-31.
- Used for (phase 5d, `blockfactor.py`): the observed weather of the
  semi-synthetic panels. Per the record, each file holds one city's daily
  maximum and minimum temperature (degrees F) and daily precipitation
  (inches), from NOAA's Applied Climate Information System, observations of
  the Global Historical Climatology Network - Daily; a city's record may join
  several stations, and its latitude and longitude are its current active
  station's. Per `README.txt`, missing values are `NA`, and a trace of
  precipitation is recorded as 0.
- Not used: the companion paper the record cites (Lai and Dzombak, Journal of
  Climate 32(14), 2019), which was not read.
- Checks: none second-hand.

## Sources of the affinity strata (phase 4b, "Detecting strata", item 2)

## fred2005eac
- Reference: Fred, A. L. N., & Jain, A. K. "Combining Multiple Clusterings
  Using Evidence Accumulation." Author manuscript (37 pp., TeX output dated
  4 January 2005), the version of IEEE TPAMI 27(6) (2005); the typeset
  journal pages were not read.
- Read: the full manuscript's extracted text; page numbers are PDF pages (the
  manuscript prints none).
- Used for:
  - The co-association matrix C(i, j) = n_ij / N, the share of N partitions
    placing i and j together (Sec. III-B, p. 9): our LP affinity is its
    weighted analogue, the LP weight of the groups holding both markets.
  - The k-cluster lifetime, "the range of threshold values on the dendrogram
    that lead to the identification of k clusters", with the longest chosen,
    the 1-cluster lifetime running from the last merge to the maximum
    distance 1.0 (Sec. III-C, p. 12, Fig. 3).
  - On random data with no structure the method returns a single cluster
    (Sec. V, p. 19).
- Checks: the lifetime definition and the single-cluster result confirmed on
  the PDF pages above.

## aydin2016balanced
- Reference: Aydin, K., Bateni, M., & Mirrokni, V. (2016). "Distributed
  Balanced Partitioning via Linear Embedding." WSDM 2016, pp. 387-396,
  doi:10.1145/2835776.2835829.
- Read: the full paper; printed page numbers.
- Used for:
  - The linear embedding: an order of the vertices from average-linkage
    (affinity) clustering (section 3.3, p. 390), then a cut of the order
    into contiguous segments by dynamic programming, a segment allowed when
    its weight is at most (1 + alpha) w(V) / k (section 5.1, p. 392). We keep
    only the upper cap, so the number of segments is free.
  - Agglomeration on a graph with distances 1 and infinity "leads to a lot of
    arbitrary tie-breaks that makes the result irrelevant" (p. 391).
- Checks: both passages confirmed on the printed pages.

## charikar2019euclidean
- Reference: Charikar, M., Chatziafratis, V., Niazadeh, R., & Yaroslavtsev, G.
  (2019). "Hierarchical Clustering for Euclidean Data." AISTATS 2019, PMLR 89.
- Read: the full paper; PDF page numbers (the PMLR PDF prints none).
- Used for: "Average-linkage has an approximation ratio of 1/3 for maximizing
  the F+ objective" (the Moseley-Wang objective), citing Moseley and Wang
  (2017) (p. 3).
- Checks: confirmed on p. 3. The origin (Moseley and Wang, NeurIPS 2017) was
  not read, so the study cites the ratio as Charikar et al. state it.

## Affinity strata readings (read, not used)
- Bergner, M., et al. (2015). "Automatic Dantzig-Wolfe reformulation of mixed
  integer programs." Math. Program. 149:391-424. Read in full. Its relative
  border area beta (eq. (8), p. 407) predicts the share of the root gap a
  decomposition closes (Table 1, p. 411); the number of blocks is enumerated,
  not chosen. Informs the study's framing; no claim rests on it.
- Khaniyev, T., Elhedhli, S., & Erenay, F. S. "Structure Detection in Mixed
  Integer Programs." INFORMS J. Computing, submitted manuscript (33 pp.).
  Read in full. Instances with a well-structured matrix still closed none of
  the LP gap (manuscript p. 28).
- Fortunato, S., & Barthelemy, M. "Resolution limit in community detection."
  arXiv:physics/0607100v2 (PNAS 2007). Read from the LaTeX source. Modularity
  merges modules with fewer than about sqrt(L/2) internal edges (eq. (17) of
  the source), which rules it out for groups of 2 to 4 markets.
- Tokuda, E. K., Comin, C. H., & Costa, L. da F. (2022). "Revisiting
  agglomerative clustering." Physica A 585, 126433. Read in full.
- Monath, N., Zaheer, M., & McCallum, A. (2023). "Online Level-wise
  Hierarchical Clustering." KDD 2023, pp. 1733-1745.
- Bateni, M., et al. "It's Hard to HAC with Average Linkage!"
  arXiv:2404.14730v2; Yu, S., et al. "DynHAC." arXiv:2501.07745v1;
  Sumengen, B., et al. "Scaling Hierarchical Agglomerative Clustering to
  Billion-sized Datasets." arXiv:2105.11653v1. Read from the LaTeX sources.
- Deng, S., & Hsu, D. (2024). "Multi-group Learning for Hierarchical Groups."
  ICML 2024, arXiv:2402.00258v3. Read the abstract: supervised learning over
  given groups, not clustering.
- Two time-series papers (arXiv:2412.20582v1, a survey of time-series
  clustering; arXiv:2601.01216v2, on spectral causality) were skimmed and
  carry nothing for the study.
- Gosgens, M., & Dreveton, M. "Recovering Small Communities in the Planted
  Partition Model." arXiv:2504.01663v3. Read from the LaTeX source: recovery
  of communities whose size grows slowly with the number of nodes. The study's
  groups have 2 to 4 markets at every n, outside that regime; no claim rests
  on it.
- Dreveton, M., Kuroda, D., Grossglauser, M., & Thiran, P. (2026). "When Does
  Bottom-Up Beat Top-Down in Hierarchical Community Detection?" JASA 121(554),
  1284-1295. Read in full; its hierarchies have communities that grow with
  the number of nodes.
- Chen, L. "Hierarchical Clustering of Networks via Hierarchical Distance
  Matrices." arXiv:2607.29296v1; Moorthy, A. K., Saradhi, V. V., & Prasad, B.
  (2026). "Graph pre-processing method for fairness in spectral clustering."
  DMKD 40:20; Zhang, Z., & Li, B. (2025). "Global understanding via local
  extraction for data clustering and visualization." Patterns 6, 101266.
  Read; none carries anything for the study.

## Sources of the Lagrangian and set-partitioning citations (PANGEO exact path docstrings)

## conforti2014ip
- Reference: Conforti, M., Cornuejols, G., & Zambelli, G. (2014). "Integer
  Programming." Graduate Texts in Mathematics 271, Springer.
- Read: chapter 8 (pp. 321-344) and section 9.2 (pp. 364-372) from the PDF's
  extracted text; printed page = PDF page - 12.
- Used for:
  - Weak duality of the Lagrangian relaxation: for any multipliers of the
    right sign, the Lagrangian value bounds the integer optimum
    (Proposition 8.1, p. 322). Condition: the relaxed rows are inequalities
    with nonnegative multipliers.
  - Relaxed equality rows take multipliers of either sign (Remark 8.6,
    p. 324); PANGEO's cover rows are equalities.
  - The Lagrangian dual equals the optimum over conv(Q) intersected with the
    relaxed rows (Theorem 8.2, p. 322, assuming that set is non-empty), and
    Dantzig-Wolfe pricing is the Lagrangian subproblem (section 8.2, p. 335).
  - Reduced cost fixing (section 9.2, p. 372; the argument is Exercise 9.18,
    p. 385).
  - Set packing, covering and partitioning as integer programs (section 2.4,
    p. 51).
- Checks: the chapter's Further Readings (p. 341) credit the early Lagrangian
  paper to Geoffrion [162] and the survey to Fisher [138] (the bibliography,
  p. 427, spells "Fischer", Manag. Sci. 27, 1-18 (1981)). Neither was read,
  so neither is cited; the docstrings that cited Geoffrion (1974) now cite
  Proposition 8.1 and Remark 8.6 above. Nemhauser and Wolsey, cited for
  reduced cost fixing, was not read either and was replaced by section 9.2.

## schrijver1986
- Reference: Schrijver, A. (1986). "Theory of Linear and Integer
  Programming." Wiley.
- Read: section 24.3 (p. 367) and the chapter notes (p. 370), from the PDF's
  extracted text; printed page = PDF page - 13.
- Used for: no docstring claim. Section 24.3 credits the Lagrangian
  relaxation to Held and Karp (1970, 1971); the notes list Fisher (1981) and
  Geoffrion (1974) as surveys. Recorded as a second attribution check on
  conforti2014ip's.
- Checks: Held and Karp, Fisher and Geoffrion not read.

## ryan1981spp
- Reference: Ryan, D. M., & Foster, B. A. (1981). "An integer programming
  approach to scheduling." In A. Wren (ed.), Computer Scheduling of Public
  Transport, North-Holland, pp. 269-280.
- Read: the full chapter, as page images (the PDF is scanned and has no text
  layer).
- Used for:
  - The set-partitioning problem min c'x s.t. Ax = e, x binary (p. 269), the
    form of PANGEO's design problem: rows are markets, columns are groups.
  - Every fractional solution of the LP has two rows r1, r2 whose shared
    columns carry total value strictly between 0 and 1 (p. 279); branching
    on the pair puts them together (columns covering exactly one of them are
    zeroed) or apart (columns covering both are zeroed), and gives "a much
    more balanced tree structure" than branching on one variable (p. 280).
- Checks: none second-hand.

## nemesch2025dichotomic
- Reference: Nemesch et al., arXiv:2504.19677v2.
- Read: p. 3, from the PDF's extracted text.
- Used for: no docstring claim. The paper attributes the dichotomic
  (weighted-sum) method for bi-objective problems to Aneja and Nair (1979),
  relevant to the covariate minimax arm. Aneja and Nair not read.

## dasilva2023rf
- Reference: da Silva and Schouery, arXiv:2308.03595v3.
- Read: sections 2.1 and 4, from the LaTeX source.
- Used for: no docstring claim yet. Section 2.1 compares Ryan-Foster
  branching with variable branching (the balance argument of ryan1981spp);
  section 4 bounds the numerical error of reduced costs with fixed-point
  diminished duals (crediting Baldacci et al. 2024, not read). Read for the
  bespoke side-constrained cover solver (task #232).

## Lagrangian and set-partitioning readings (read, not cited)
- Nascimento and Simonetti, J. Comb. Optim. 52:17 (2026): Ryan-Foster versus
  SOS branching on a vehicle routing set partitioning model; mixed on single
  laps (SOS faster on 12 instances, Ryan-Foster on 11), Ryan-Foster ahead
  after their improvements.
- arXiv:2604.05232v1 (RECORD): state-based dynamic programming with dominance
  for knapsack (COMBO / MINKNAP lineage); background for the side row.
- Oliveira, Lima and Roboredo, J. Heuristics 32:34 (2026), section 4.5: a set
  partitioning model over a pool of routes found by local search closes the
  gap from 1.84% to 0.01% on average; background for a pool incumbent.
- Not cited and not checked: Lubbecke and Desrosiers, Jansson, and Neumaier
  and Shcherbina, still cited in columns.py for column generation and
  rigorous LP bounds; their entries are outstanding.

## Sources of the solver benchmark grid (`recast_grid.py`)

## recast2026geolift
- Reference: Recast, "geolift-simulation-study" (GitHub repository
  getrecast/geolift-simulation-study), file `src/R/generate_panels.R` on
  branch `main` as downloaded on 2026-12-11 (560 lines, SHA-256
  b9e3819b61facba81da483b02e6308bb76b6d935e01258f5a79d740fb00dbd15). The
  commit hash was not recorded. The repository had no LICENSE file on that
  date, so no code from it is copied here.
- Read: `generate_panels.R` in full, as source text. No other file of the
  repository was read.
- Used for:
  - The form of a panel: Y_cf[i,t] = baseline_i * trend_t * season_t *
    exp(noise_level * scale_i * ar_noise[i,t]) with scale_i =
    sqrt(noise_baseline_i / mean(noise_baselines)) (the comment at lines
    183-185; the code at lines 228-256). Baselines are lognormal with the
    mean pinned at `baseline_mean` and sorted (lines 136-140); the trend is
    1 + trend_slope * t (line 228); the season is 1 + amplitude * a
    day-of-week profile with day 1 a Monday (lines 72, 232); the noise is
    AR(1) on standard normal innovations (lines 240-245).
  - The parameter values: 20 control markets, 105 days of which 90 precede
    treatment, baseline mean 4000 and spread 0.6, trend slope 0.001,
    seasonal amplitude 0.10, autocorrelation 0.30, noise level 0.20,
    outlier multiplier 5 (lines 36-95; the autocorrelation is assigned
    at line 81).
  - The scenarios: A1 the defaults, A2 the treated market's baseline times
    5, A3 9 controls, A4 45 days of which 30 precede treatment (lines
    311-320). In A2 the treated market is the one closest to the median
    baseline, chosen before the inflation, and the inflation does not enter
    the noise scale (lines 146-166, 384-389).
  - The file's own caveat: markets share the trend and the season and
    differ only in level and noise (lines 17-22).
- Checks:
  - The study reads the process through mlsynth's port,
    `mlsynth.utils.geox_helpers.simulate.simulate_recast_panel`. The port's
    defaults, scenario table and the order of its steps were compared with
    the lines above and agree. The port draws from numpy's generator, so
    its panels follow the same process and are not the R script's panels
    draw for draw.
  - What is this study's and not the source's: three independent draws of
    one scenario as the KPI and two covariates, the market counts 40, 60
    and 75 (the source fixes 21, or 10 in A3), the design and held-out
    windows, and the absence of a treatment effect. A3 is left out because
    the grid varies the market count itself.
  - The source's Monte Carlo results (bias, coverage, false-positive rates
    by tool) were not read for this study and nothing here rests on them.

## cifuentes2025
- Reference: Cifuentes, D., Dey, S. S., & Xu, J. (2025). "Lagrangian Dual for
  Integer Optimization with Zero Duality Gap that Admits Decomposition."
  In IPCO 2025, LNCS 15620, pp. 184-198. doi:10.1007/978-3-031-93112-3_14.
- Read: pp. 184-196, from the PDF's extracted text, page numbers from the
  printed headers.
- Used for:
  - Pricing the agreement of products of copied binaries, and the zero gap when
    every product is priced (section 2.2, Theorem 1, p. 189).
  - A zero gap over several blocks through a tree decomposition (Theorem 5,
    p. 193), and the example where the plain construction leaves a gap (eq. (17),
    p. 192).
  - The gaps after 1,200 s (Tables 1 and 2, p. 195).
- What is this study's and not the source's: the two ways of cutting the cover
  into blocks, and the bounds derived for them.
- Checks: the proofs were not worked through.

## boschetti2008
- Reference: Boschetti, M. A., Mingozzi, A., & Ricciardelli, S. (2008). "A dual
  ascent procedure for the set partitioning problem." Discrete Optimization 5,
  pp. 735-747.
- Read: pp. 735-739, from the PDF's extracted text.
- Used for: the multipliers of the prototype's node bound (Theorem 1, p. 737),
  their bound against the Lagrangian bound at the same multipliers (Theorem 2,
  p. 738), and the two bounds' common maximum (Corollary 2, p. 739).
- What is this study's and not the source's: the use at the nodes of a tree, and
  the counts.

## ahuja2000
- Reference: Ahuja, R. K., Orlin, J. B., & Sharma, D. (2000). "Very large-scale
  neighborhood search." International Transactions in Operational Research 7,
  pp. 301-317.
- Read: section 3, from the PDF's extracted text.
- Used for: the improvement graph of the cyclic exchange, and the equivalence of
  improving exchanges and negative subset-disjoint cycles (Theorem 1, p. 306,
  which the source credits to Thompson and Orlin 1989; that report was not seen).

## thompson1993
- Reference: Thompson, P. M., & Psaraftis, H. N. (1993). "Cyclic transfer
  algorithms for multivehicle routing and scheduling problems." Operations
  Research 41(5), from p. 935.
- Read: pp. 935-936 only.
- Used for: the origin of the cyclic transfer. No result is taken from it.

## rambachan2023
- Reference: Rambachan, A., & Roth, J. (2023). "A More Credible Approach to
  Parallel Trends." The Review of Economic Studies 90(5), 2555-2591.
- Version read: the published article (upload, sha256
  cc1fda3fe1f0235c17a61c9dced19c37437fa04c4a31a89197610efe1ca5e70b); pp.
  2555-2567 and 2582-2583. The online appendix was not read.
- Used for: the multiple in `mlsynth/utils/pangeo_helpers/sensitivity.py`.
  Section 2.4.1, p. 2563: the change in the violation of parallel trends
  between consecutive periods after the treatment is at most a multiple of the
  largest such change before it, and a multiple of 1 is a natural benchmark
  when the two spans are of similar length. Section 6.1.3, p. 2583: report how
  the conclusion changes with the multiple, and the value at which it does.
- Difference: PANGEO's multiple is on the average gap over a run as long as the
  experiment, not on the change from one period to the next, and no interval of
  theirs is computed.
