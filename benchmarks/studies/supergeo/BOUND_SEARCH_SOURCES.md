# Digest: 25 uploaded sources for the stronger-lower-bound search (PANGEO exact design)

Prepared for the search described in `benchmarks/studies/supergeo/BOUND_SEARCH.md` and
PANGEO_ROADMAP.md phase 3b, "The relaxation, measured". The sources were read as data. No code
from them was run. PDFs were read with `pdftotext -layout`; the five arXiv sources were read as
.tex. Page numbers are the printed ones (header or footer) unless marked "PDF p.". Results the
sources cite from elsewhere are marked "cited, not checked at origin".

Notation used below for our problem. Markets i = 1..n with time-centred paths A_i in R^T;
G = A A^T (n x n Gram matrix); a design covers the markets by groups of 2..2Q markets (at least k
groups); group g with halves a, b (|a|, |b| <= Q) costs c_g = ||m_a - m_b||^2 (m = mean path; the
paths are centred, so level removal is automatic). Column LP: min sum c_G x_G, sum_{G ni i} x_G = 1,
sum x_G >= k, x >= 0. Directions: (G) geometry / clustering relaxations, (P) projection or
decomposition over directions of R^T, (L) Lagrangian decomposition / other dualizations,
(C) valid inequalities and Benders cuts, (D) discrepancy / number partitioning / vector balancing,
(S) strengthening the Lagrangian dual, (Q) copositive / completely positive / RLT / binary SDP.

One identity check made while reading (my derivation, not from a source): for a group with halves
of sizes p and q, W(G) - W(a) - W(b) = (pq/(p+q)) ||m_a - m_b||^2 (the standard between-group
decomposition). So c_G = ((p+q)/(pq)) [W(G) - W(a) - W(b)]: the factor is 1 for a 2|2 split (the
roadmap checked the identity "on every quadruple"), 2 for a pair (1|1) and 3/2 for a triple (1|2).
"A design costs W(groups) - W(halves)" is exact only when every group is 2|2; in general each group
carries the weight (p+q)/(pq). Any bound built on the W-difference form has to carry this weight.

---

## Part 1. Per-source records

### 1. Burer, "On the copositive representation of binary and continuous nonconvex quadratic programs", Math. Program. Ser. A 120 (2009) 479-495, DOI 10.1007/s10107-008-0223-z. [Q]

Read: whole paper, pp. 479-495 (sections 1-6, references skimmed).

- Problem (P), p. 481: min x'Qx + 2c'x s.t. a_i'x = b_i (i = 1..m), x >= 0, x_j in {0,1} for j in B.
  All general linear constraints are equations.
- Key assumption (1), p. 481: "x in L => 0 <= x_j <= 1 for all j in B", where
  L := {x >= 0 : a_i'x = b_i for all i}. If not implied it can be enforced by adding x_j + s_j = 1,
  s_j >= 0. Consequence (2), p. 482: d in L_inf (recession cone of L) => d_j = 0 for j in B.
- Completely positive program (C), p. 482: min Q.X + 2c'x s.t. a_i'x = b_i, a_i'X a_i = b_i^2
  (i = 1..m), x_j = X_jj (j in B), [1 x'; x X] in C*_{1+n} (completely positive cone).
  "In comparison with (P), (C) contains O(n^2) number of variables but only twice as many general
  equations."
- Proposition 2.1, p. 482: Feas+(P) subset Feas+(C) = Feas+(P) + L+_inf. Proof (Lemmas 2.2, 2.3,
  pp. 483-484) uses the equality case of Cauchy-Schwarz on the squared equalities to show every
  rank-one term z^k/zeta_k of a CP decomposition lies in L, then x_j = X_jj forces binarity.
- Corollary 2.4, p. 484: Conv(Feas(P)) = {x : (x, X) in Feas(C) for some X}.
  Corollary 2.5, p. 484: if Feas(P) is bounded, Feas+(P) = Feas+(C).
- Theorem 2.6, p. 484: "(C) is equivalent to (P), i.e.: (i) opt(C) = opt(P); (ii) if (x*, X*) is
  optimal for (C), then x* is in the convex hull of optimal solutions for (P)."
- Theorem 3.1, p. 487, under condition (8), p. 485 (exists y with sum y_i a_i >= 0 and
  sum y_i b_i = 1, alpha := sum y_i a_i): the reduced program (C'), X in C*_n with alpha'X alpha = 1,
  is also exact. (C) never has an interior: (b_i; -a_i) is in the null space of [1 x'; x X], and
  "This argument also shows that the lack of interior for (C) will also hold for any semidefinite
  relaxation" (p. 487). (C') can have one.
- p. 492: "our approach does interestingly require that each linear constraint be squared and added
  as a redundant homogeneous quadratic equation."
- Section 5, p. 493: the SDP relaxation with a_i'X a_k = b_i b_k for all pairs (i, k), x_j = X_jj,
  [1 x'; x X] psd, and the remark that approximating C* and adding valid constraints "can actually
  be combined in a single intuitive framework".

Use for us: Theorem 2.6 makes any binary-assignment formulation of PANGEO exact as a CPP; the
relaxations that can be computed are DNN (psd + nonnegative) or Parrilo-type inner cones. Question 1
below works out whether the DNN beats the column LP: in the market-assignment lift it does not
(uniform shape proved, mixed shapes open); in the group lift it contains RLT-2 (strong, as expensive
as RLT-2 or more).

### 2. Guignard and Kim, "Lagrangean decomposition: a model yielding stronger Lagrangean bounds", Math. Program. 39 (1987) 215-228. [L, S]

Read: pp. 215-224 in full (sections 1-3 and 4.1), pp. 225-228 skimmed.

The paper is written for maximization: (P) Max{fx | Ax <= b, Cx <= d, x in X}, p. 217; (P') adds a
copy y = x with Ay <= b, y in Y for any Y containing X; FS(P') assumed compact.
- (LDu) = Max{(f - u)x | Cx <= d, x in X} + Max{uy | Ay <= b, y in Y}; (LRv) dualizes Ax <= b.
  Theorem 3.1 [Guignard (1984b)], p. 217: for v0 in OS(R), u0 = v0 A, and (x0, y0) optimal in
  (LDu0): "(i) V(LRv0) - V(LDu0) = v0(b - Ay0) and (ii) V(D) <= V(R)." (For a max problem the
  decomposition dual is at least as tight as the relaxation dual.) Two sources of improvement,
  p. 218: complementary slackness slack, and multipliers u outside {vA : v >= 0}.
- Primal interpretation: Lemma 3.2 and Theorem 3.3 [Kim (1985)], Corollary 3.4, p. 219:
  V(D) = V(Q) with (Q) Max{fx | x in Co{x | Ax <= b, x in Y} and Co{x | Cx <= d, x in X}}
  ("optimizing the primal objective function on the intersection of the convex hulls").
- Definition 3.5, p. 219: F is Y-convex if Co{F cap Y} = Co{F} cap Co{Y}. Theorem 3.6 and
  Corollary 3.7, p. 220: if {x | Ax <= b} is Y-convex and {x | Cx <= d, x in X} is compact, then
  V(D) = V(R). Lemma 3.9, p. 221: for X = R^p_+ x Z^{n-p}, X-convexity is Geoffrion's Integrality
  Property and conversely.
- Corollary 3.10 [Kim (1985)], p. 221: "If either the x- or y-problem has the X-convexity
  [Integrality] Property, V(D) is equal to the stronger of the two Lagrangean bounds obtained by
  relaxing one or the other of the two sets of constraints." So a strict gain over both relaxation
  bounds needs neither subproblem to have the Integrality Property (necessary, not sufficient).
- p. 218: strengthen further by keeping a third constraint set in both subproblems, or adding to each
  subproblem a surrogate of the other's constraints.
- Example 3.4, pp. 222-223: knapsack with LP 6.688, V(R1) = 5.84, V(R2) = 6.6, V(D) >= 4.5 (and
  = 4.5 at the stated u), optimum 4.

Use for us: decides which alternative dualizations can help (Question 2 and Part 2, direction L).

### 3. Guignard, "Lagrangean Relaxation", TOP 11(2) (2003) 151-228. [L, S]

Read: the PDF holds pp. 151-200 only (the paper and its references end inside p. 200; the issue's
pages 201-228 are not in the file). Read pp. 151-172 and 189-195 closely, the rest skimmed.

- Theorem 5.1 (Geoffrion 1974), p. 157: (LR) is equivalent to (PR) min{fx | Ax <= b,
  x in Co{x in X | Cx <= d}}, v(LR) = v(PR) (with a remark that it can fail for non-rational data).
- Definition 5.1, p. 158 (Integrality Property: Co{x in X | Cx <= d} = {x | Cx <= d}) and
  Corollary 5.1, p. 158: then v(LP) = v(PR) = v(LR) <= v(P). "Remember that any Lagrangean
  relaxation bound is always at least as good as the LP bound, never worse."
- Lagrangean decomposition, pp. 167-168, Theorem 7.1 (p. 168): v(LD) = max_lambda [min_x{(f -
  lambda)x | Ax <= b, x in X} + min_y{lambda y | Cy <= d, y in X}] equals min{fx | x in Co{x in X |
  Ax <= b} cap Co{x in X | Cx <= d}}. Corollary 7.1, p. 168: "If one of the subproblems has the
  Integrality Property, then v(LD) is equal to the better of the two LR bounds"; "If both
  subproblems have the Integrality Property, then v(LD) = v(LP)."
- Lagrangean substitution and aggregate copy constraints Dx = Cy, pp. 171-173 (bound between LP and
  full LD, Example 7.4).
- Relax-and-cut and dualized cuts, pp. 190-192: a dualized cut that every point of the old
  intersection already satisfies cannot improve the bound (11.1, GAP example, p. 191-192).
  11.2, p. 192: kept cuts help only if they shrink the convex hull of the kept-constraint integer
  set; a surrogate of the dualized constraints kept in the subproblem can strengthen the bound
  (Example 11.1, Figs. 8-9, pp. 192-193).

Use for us: the same theory as source 2 in minimization form, plus the rule for when cuts can
strengthen a Lagrangian bound (direction S).

### 4. Anstreicher, "Semidefinite programming versus the reformulation-linearization technique for nonconvex quadratically constrained quadratic programming", J. Glob. Optim. 43 (2009) 471-484, DOI 10.1007/s10898-008-9372-0. [Q]

Read: pp. 471-482 closely, pp. 483-484 skimmed.

- RLT with equality constraints, p. 473: "it suffices to consider the constraints on X obtained by
  multiplying individual equality constraints by each variable x_j [8, Remark 8.1]" (cited, not
  checked at origin). SDP side, p. 474: add only the squared constraints a_i'x = b_i =>
  a_i'X a_i = b_i^2.
- Theorem 1, p. 476: for l = 0, u = e, 0 < x1 <= x2 <= .5, the volume of the RLT region for
  (X11, X22, X12) is x1^2 x2, with an explicit formula for the SDP+RLT region.
- Theorem 2, p. 477: on 0 <= x <= 1 (two variables), the RLT region has volume 1/60 and RLT+(3) has
  1/240: adding psd of the 3x3 principal submatrix "removes exactly 75% of the feasible region".
  The author adds: "in general there is no simple relationship between the volumes of different
  relaxations and the quality of bounds obtained using them."
- Theorem 3 ([1] = Anstreicher and Burer; cited, not checked at origin), p. 479: for n = 2 and
  0 <= x <= e, {X~ psd, (x, X) RLT-feasible} equals the convex hull of the lifted points.
- Computation, pp. 479-480 (Table 1, box QPs, n = 30): SDP gaps an order of magnitude below RLT and
  SDP+RLT an order of magnitude below SDP; SDP+RLT took over 200 s against about 1 s.
- Circle packing (Conjecture 4, p. 481): RLT bound 2, SDP bound 1 + 1/(n-1) with RLT adding nothing.

Use for us: dominance is by inclusion (SDP+RLT inside each). For a binary assignment problem with
equality cover rows, psd plus the squared rows already implies the RLT equality products (null-space
argument, Burer p. 487), and nonnegativity of X gives the bound-factor products, so "SDP+RLT" =
Burer's DNN (Question 3).

### 5. Anstreicher, "Kronecker Product Constraints for Semidefinite Optimization", manuscript dated June 6, 2016 (no venue printed in the file; 5477.pdf). [Q]

Read: pp. 1-6 closely, the computational section skimmed.

- Proposition 1, p. 2: (A x B)(C x D) = AC x BD; A, B psd => A x B psd.
- Construction, p. 2: from G(x) psd and H(x) psd (affine in x), replace x_i x_j by X_ij in
  G(x) x H(x) to get K(x, X) psd. Example 1, p. 2: two linear inequalities give the ordinary RLT
  constraint. Example 2: linear x SOC gives SOC-RLT. Example 3: SOC x SOC gives "KSOC".
- Lemma 1, p. 3: KSOC implies every SOC-RLT constraint from a supporting hyperplane a'x <= 1,
  ||a|| = 1. Lemma 2, pp. 4-5: KSOC implies both SOCs, and X = xx' when either is tight.

Use for us: none direct. Our constraints are linear equalities over binaries; the Kronecker products
that add anything would be of [1 x'; x X] with itself, which needs degree-4 moments (a second level
of lifting), more expensive than RLT-2. Not relevant to a node-affordable bound.

### 6. Anstreicher, "Solving Two-Trust-Region Subproblems using Semidefinite Optimization with Eigenvector Branching", submitted manuscript dated February 11, 2022 (eigbranch.pdf). [Q, C]

Read: pp. 1-12 closely, experiments skimmed.

- Proposition 2.1 ([19] = Saxena, Bonami and Lee; cited, not checked at origin), pp. 3-4: if Y-bar is
  SDP-feasible with a'x-bar = theta, a'X-bar a > theta^2, and mu- <= a'x <= mu+ on the feasible set,
  then every rank-one feasible Y satisfies one of a'x >= theta, a'Xa <= (theta + mu+)a'x - theta mu+,
  or a'x <= theta, a'Xa <= (theta + mu-)a'x - theta mu-. a = top eigenvector of X-bar - x-bar x-bar'.
- Lemma 3.1, p. 11: an auxiliary SDP over Y+ + Y- = Y-bar with each side satisfying its half of the
  disjunction; its dual matrix S-bar gives a valid cut S-bar . Y <= 0 for the convex hull of rank-one
  solutions.

Use for us: a separation scheme for cuts valid for the convex hull of designs but not for the DNN. In
the market-assignment lift the DNN contains the column-LP image (Question 1), so a disjunctive cut
of this kind is one way to cut that image. It is valid; whether it cuts the LP image by a useful
amount is unmeasured. Symmetry over slots means a single cut should be averaged over the slot and
side permutations (the average of a valid cut over a symmetry of the feasible set is valid). Each
separation is an SDP of size about 2nN. Expensive; a research option, not a node bound.

### 7. de Roux, Peng and Bernal Neira, "Spectral Outer-Approximation Algorithms for Binary Semidefinite Problems", arXiv 2506.18265v1 (.tex source). [Q]

Read: sections 1-4 of arxiv-format.tex closely (lines 135-640), experiments skimmed.

- Theorem (stated as "Theorem 9 of [de2023integrality]"; cited, not checked at origin), section 2.3:
  a BQCQP min x'Cx + 2d0'x s.t. x'A_i x + 2d_i'x <= b_i, Dx = t, x in {0,1}^n is equivalent to the
  BSDP with <C, X> + 2d0'x, <A_i, X> + d_i'x <= b_i, Dx = t, X - xx' psd, Diag(X) = x, x binary.
  (The linear term appears as d_i'x in the BSDP constraints and 2d_i'x in the BQCQP, as printed.)
- Outer approximation (section 3): polyhedral P_T = {X : <T, X> >= 0, T in T} with T psd; the
  OA problem is a MILP and a valid lower bound; Lemma (lem:finiteSDP): dual matrix S' of the SDP
  with integer entries fixed gives a cut that excludes that integer assignment unless optimal.

Use for us: an exact method (MILP master over the integer entries), not a cheap bound. Its root LP is
weaker than the SDP, which phase 3b measured as weak. Not relevant to a stronger root bound.

### 8. Piccialli, Sudoso and Wiegele, "SOS-SDP: an Exact Solver for Minimum Sum-of-Squares Clustering", arXiv 2104.11542v3 (23 Dec 2021). [G]

Read: pp. 1-17 closely, pp. 26-30 (discussion of results), the rest skimmed.

- Peng-Wei 0-1 SDP (3), p. 6: min <-W, Z> s.t. Ze = e, tr Z = k, Z >= 0, Z^2 = Z, Z = Z'
  (W_ij = p_i'p_j). Theorem 2.3, p. 7: equivalent to (4) with Z psd and rank Z = k. Relaxation (5),
  p. 7: drop the rank.
- Inequalities, pp. 7-8: pair (6) Z_ij <= Z_ii; triangle (7) Z_ij + Z_ih <= Z_ii + Z_jh; clique (8)
  sum_{i<j in Q} Z_ij >= 1/(n - k + 1) for |Q| = k + 1. Lemma 2.4, p. 8: (8) valid, using "the
  cardinality of a cluster can be at most n - k + 1", so Z_ii >= 1/(n - k + 1).
- Lemma 4.1, p. 15: Z psd, Z >= 0, Ze = e => eigenvalues of Z <= 1.
- Theorem 4.3, p. 15 (proof p. 16): rigorous ("safe") lower bound from an approximate dual:
  p* >= sum y_i + k y_{n+1} + b'u - l'v + u'w + z-bar sum_{i: lambda_i(S~) < 0} lambda_i(S~), with
  S~ the dual slack and z-bar = 1 the eigenvalue bound of Lemma 4.1 (after Jansson et al.; cited,
  not checked at origin).
- p. 29: "the difficulty (and the gap) of the SDP relaxation (9) increases when the boundary of the
  clusters are confused, and this phenomenon becomes more frequent when the number of clusters is
  high with respect to the number of points".

Use for us: (i) explains why Peng-Wei-type SDPs are weak here (many small clusters); (ii) Theorem 4.3
is the template for turning any SDP-based bound into a certificate checkable in exact arithmetic
(the bar in BOUND_SEARCH.md asks for one): it needs only a dual point and an eigenvalue bound on the
primal feasible set. For the halves/groups pair, Lemma 4.1 gives eigenvalue bounds of 1 for Z_h and
Z_g.

### 9. Zha, He, Ding, Simon and Gu, "Spectral Relaxation for K-means Clustering", NIPS 2001 (Advances in NIPS 14). [G]

Read: all 8 pages. No page numbers are printed; pages below are PDF pages.

- Section 2, PDF p. 2-3: ss(Pi) = trace(A'A) - trace(X'A'AX) with X = diag(e/sqrt(s_1), ...,
  e/sqrt(s_k)) (orthonormal cluster indicator).
- Ky Fan theorem, PDF p. 3: lambda_1 + ... + lambda_k = max_{X'X = I_k} trace(X'HX).
- Bound (4), PDF p. 3: "min_Pi ss(Pi) >= trace(A'A) - max_{X'X=I_k} trace(X'A'AX) =
  sum_{i=k+1}^{min{m,n}} sigma_i^2(A) ... This gives a lower bound for the minimum of the
  sum-of-squares cost function." Remark, PDF p. 4: A may be replaced by A - ae' for any a.
  Remark, PDF p. 4: the distance-matrix form gives (1/2) sum of the k smallest eigenvalues of W,
  "Unfortunately, some of the smallest eigenvalues of W can be negative."
- Conditions: any partition into k nonempty clusters; no size constraints enter.

Use for us (G, D): the same argument applies to PANGEO's cost. c_G = rho_G u_G'G u_G with u_G the
unit vector proportional to 1_a/|a| - 1_b/|b| (sum zero, disjoint supports across groups) and
rho_G = 1/|a| + 1/|b| >= 2/Q. Hence, for any design with N >= k groups, cost >= (2/Q) times the sum
of the k smallest eigenvalues of PGP restricted to the subspace orthogonal to 1 (P the centring
projector across markets). Valid and closed-form. Two reasons it will not help: it is zero whenever
k <= n - rank(PAA'P), i.e. whenever T - 1 < n - k roughly; and it is a relaxation of the Peng-Wei
pair SDP of phase 3b (that SDP contains Z_h - Z_g psd, eigenvalues <= 1 and the trace, which is the
Fan problem), which measured 60-73% below the optimum. Not a candidate.

### 10. Aloise, Hansen and Liberti, "An improved column generation algorithm for minimum sum-of-squares clustering", Math. Program. Ser. A 131 (2012) 195-220, DOI 10.1007/s10107-010-0349-7. [G, C]

Read: pp. 195-211 closely, tables skimmed.

- Formulation (3), p. 199: set partitioning over all clusters with sum z_t = k; replaceable by
  sum a_it z_t >= 1 and sum z_t <= k. Dual (4), p. 200. Ryan-Foster branching, p. 200.
- Huygens' theorem, p. 201: cluster scatter = sum of pairwise squared distances / cardinality.
- Proposition 1, p. 202 and Proposition 2, p. 203 (plane: at most 2n(n-1) regions, so the pricing is
  polynomial in the plane).
- Proposition 4, p. 208: an optimal pricing column is a clique of the graph with edge ij iff
  ||p_i - p_j|| <= sqrt(lambda_i) + sqrt(lambda_j); pairs violating it can be given coefficient M.
- p. 210: dual bounds estimated from an upper-bound solution are "exact whenever UB is the optimal
  solution and no integrality gap exists".

Use for us: confirms the MSSC column LP is tight in practice (Tables 2-13; the roadmap already cites
them). Proposition 4 is a pricing-pruning rule, the MSSC analogue of reduced-cost filtering; it does
not transfer as a bound, and PANGEO's cheap groups are not local, so the clique graph would be dense.
Not a bound source.

### 11. Liberti and Manca, "Side-constrained minimum sum-of-squares clustering: mathematical programming and random projections", J. Glob. Optim. 83 (2022) 83-118, DOI 10.1007/s10898-021-01047-6. [G, P]

Read: pp. 83-104 closely (sections 1-4), section 5 skimmed, section 6.

- Side constraints, section 2.3.1, pp. 87-89: cluster-level (min / max cardinality) and instance-level
  (must-link / cannot-link); handled as added MP constraints, no special structure exploited.
- Proposition 3.2, p. 91: dropping the centroid-definition constraints in (8) is an exact
  reformulation (centroids optimal by Lemma 3.1).
- Norm bounds, Proposition 4.1 and (19)-(21), p. 95: with (15) the infinity-norm and (18) the 1-norm
  versions, val(15) <= val(MSSC) <= val(18), (1/m) val(18) <= val(MSSC) <= m val(15). Deterministic.
- Theorem 4.2, p. 98 (from Vershynin [59, Prop. 9.3.2]; cited, not checked at origin): sub-Gaussian
  projection preserves distances up to additive delta "with high probability".
  Remark 4.11, p. 103: by Eckart-Young, ||P_{rho-k}||_F^2 = ||P - P_k||_F^2 <= the MSSC optimum
  (the deterministic spectral bound again). Theorem 4.12, p. 103: approximation ratio phi(delta, gamma)
  holding with high probability.

Use for us: random projections give only high-probability approximations, never a valid
deterministic lower bound (the projection T = T'/sqrt(d) is not a contraction). A deterministic
version exists only for an orthogonal projector Pi: ||Pi v|| <= ||v|| gives OPT(A) >= OPT(Pi A); the
projected instance is the same hard problem in lower dimension. The infinity-norm bound (19) is valid
but needs the infinity-norm design problem solved exactly; its LP (big-M, section 5.1) is weaker.
Not a candidate.

### 12. Tang, Yang, Zeng and Zhan, "Size Constrained Clustering With MILP Formulation", IEEE Access 8 (2020) 1587-1599, DOI 10.1109/ACCESS.2019.2962191. [G]

Read: pp. 1587-1592 closely, experiments skimmed.

- Problem (1)-(2), pp. 1589-1590: k-means with a given multiset of cluster sizes {s_j}; an auxiliary
  k x k assignment q matches clusters to sizes.
- Theorem 1, p. 1592: the constraint matrix on the observation-partition variables is totally
  unimodular, so with centres fixed the assignment step is a MILP with few integer variables.

Use for us: a k-means-type heuristic (alternating assignment and centre updates); it produces no lower
bound. The TU fact concerns assignment to fixed centres, which our cost does not have. Not relevant.

### 13. Spencer, "Six Standard Deviations Suffice", Trans. Amer. Math. Soc. 289(2) (1985) 679-706 (JSTOR copy). [D]

Read: pp. 679-683, 698-706 closely, middle sections skimmed.

- Theorem 1, p. 679: n linear forms in n variables with |a_ij| <= 1 have signs with every
  |L_i| <= K sqrt(n) (existence: an upper bound on discrepancy). Komlos conjecture, p. 680.
- Section 8, "Best possible", p. 703. Theorem 19: there are a_ij in {-1, +1} with
  |L_i(eps)| >= k sqrt(n)(1 + o(1)) for some i, for every sign vector. Proof 2 (Hadamard), p. 703:
  with orthogonal columns v_j, |v_j| = sqrt(n), "for all eps ... |eps_1 v_1 + ... + eps_n v_n| =
  [|v_1|^2 + ... + |v_n|^2]^{1/2} = n", hence some |L_i| >= sqrt(n).

Use for us (D): the one instance-specific lower-bound argument in the discrepancy sources is Proof 2's
orthogonality identity, generalised: ||sum eps_j v_j||^2 >= lambda_min(V'V) ||eps||^2 for every sign
vector. Applied group by group it is weaker than the exact group costs the column LP already uses;
applied to the whole design it becomes the Ky Fan bound of source 9 (which is dominated). Theorem 1
and its relatives are upper bounds (existence of good colourings): useless for a lower bound on cost.

### 14. Bansal, "Constructive Algorithms for Discrepancy Minimization", arXiv 1002.2259v4 (9 Aug 2010) (FOCS 2010 per source 15's abstract). [D]

Read: pp. 1-5 closely, the algorithmic sections skimmed.

- Theorems 1.1, 1.2, 1.3, pp. 2-3: constructive upper bounds O(n^{1/2}), O(t^{1/2} log n),
  O(lambda log(nm)) with lambda the hereditary discrepancy.
- p. 3: the vector-discrepancy SDP (1)-(2) (||sum_{i in S_j cap W} v_i||^2 <= lambda^2,
  ||v_i||^2 = 1). "Being a relaxation, clearly hervecdisc(S) <= herdisc(S)", and
  herdisc(S) = O(hervecdisc(S) log(mn)).
- p. 3, citing Charikar et al. [8] (cited, not checked at origin): for some set systems with m = O(n),
  no polynomial algorithm can distinguish discrepancy 0 from Omega(sqrt(n)) unless P = NP.

Use for us: the only lower-bound content is that an SDP relaxation lower-bounds discrepancy, the
direction phase 3b already measured (weak). The Charikar et al. hardness says that for set-system
discrepancy no polynomial-time lower bound can be tight in the worst case (unless P = NP); it says
nothing specific about PANGEO but warns against expecting a cheap tight bound. No usable bound.

### 15. Larsen, "Constructive Discrepancy Minimization with Hereditary L2 Guarantees", arXiv 1711.02860v4 (.tex source; theorem numbers inferred from the source order, not compiled). [D]

Read: intro.tex, eigenbounds.tex in full; upper.tex, l2algorithm.tex skimmed.

- Determinant lower bound (Lovasz, Spencer and Vesztergombi; cited, not checked at origin), intro
  (label thm:determinantbound, Theorem 1 by source order): herdisc(A) >= max_k max_B
  (1/2)|det B|^{1/k}, B over k x k submatrices.
- Chazelle-Lvov bounds and trace bound; Matousek-Nikolov-Talwar herdisc_2 = Omega((1/lg n)
  sum_k sqrt(lambda_k/(mn))) (all cited, not checked at origin).
- New results: thm:eigenInfty: herdisc(A) >= (k/(2e)) sqrt(lambda_k/(mn)) for k <= min{n, m},
  lambda_k the k-th eigenvalue of A'A; thm:eigenInftyDetails: herdisc(A) >= (1/2)(prod_{i<=k}
  lambda_i / (C(n,k) C(m,k)))^{1/(2k)}; cor:trace; thm:l2determinant; cor:l2eigen:
  herdisc_2(A) >= (k/e) sqrt(lambda_k/(8 pi m n)).
- Lemma lineardeterm: lindisc_2(A) >= sqrt(n/(2 pi e m)) det(A'A)^{1/(2n)}, by a volume (covering)
  argument; Lemma linher: lindisc_2 <= 2 herdisc_2.
- Inconsistency in the source: thm:l2determinant reads sqrt(n/(8 pi e m)) in intro.tex and
  sqrt(nm/(8 pi e)) in its restatement in eigenbounds.tex. The proof (Lemma lineardeterm with
  Lemma linher) gives sqrt(n/(8 pi e m)), so the intro version is the one the proof supports.

Use for us: all of these lower-bound hereditary or linear discrepancy, a maximum over column subsets
(herdisc) or over shifts c (lindisc). They certify that some sub-instance or some shifted instance is
hard; they do not lower-bound the discrepancy of the given instance, which can be 0 while herdisc is
large. Our cost is the instance's own balance (fixed shift: equal-weight halves). Useless as a lower
bound on PANGEO's cost.

### 16. Bansal, Jiang and Meka, "Resolving Matrix Spencer Conjecture Up to Poly-logarithmic Rank", arXiv 2208.11286v2 (29 Aug 2022). [D]

Read: pp. 1-4 closely, the proofs skimmed.

- Theorem 1.3, p. 2: for symmetric d x d A_i with ||A_i||_op <= 1 and rank <= n/log^3 n, signs with
  ||sum x_i A_i||_op = O(sqrt(n)) can be found efficiently (an upper bound).
- Corollary 1.4: a qubit lower bound for quantum random access codes (a lower bound in communication
  complexity, unrelated to a lower bound on the cost of a partition).

Use for us: not relevant.

### 17. Hooker, "Logic-Based Benders Decomposition: Theory and Applications", Synthesis Lectures on Operations Research and Applications, Springer 2024, ISBN 978-3-031-45039-6, DOI 10.1007/978-3-031-45039-6. [C, L]

Read: front matter, chapter 2 (pp. 11-24), chapter 3 to section 3.2.4 (pp. 25-31), sections 4.2 and
4.6 (pp. 61-63, 73-75); chapter 5 (applications survey) not read.

- Inference dual (2.2), p. 12; Lemma 2.1, p. 13: any dual-feasible (v, P) gives a lower bound
  (weak duality). "if a problem is solved by branching, the branching tree that proves optimality or
  infeasibility can be regarded as a solution of the inference dual."
- LBBD, section 2.3, p. 14: problem min f(x, y) s.t. C(x, y), C'(x, w); subproblem SP(x-bar);
  a Benders cut z >= B_x-bar(x) is valid when "(B1) B_x-bar(x) <= f(x, y) for any (x, y, w) feasible
  in (2.4). (B2) B_x-bar(x-bar) = v*(x-bar)." Master (2.5), p. 14.
- Lemma 2.2, p. 15: z^k <= z* <= v* in every iteration (master value is a valid lower bound). Theorem
  2.1, p. 16: finite termination for finite master domains.
- Classical cut, section 2.4, pp. 17-18: z >= f(x) + u-bar(b - g(x)) from an optimal LP dual u-bar;
  feasibility cut u-bar(b - g(x)) <= 0 from a Farkas ray.
- Decoupled subproblems, section 2.6, pp. 20-22, Corollary 2.1, p. 21: per-component cuts
  z_i >= B^i_x-bar(x) with z >= phi(z_1, ..., z_m), phi nondecreasing.
- Nogood cuts, section 3.2, pp. 27-30: simple optimality cut (3.2),
  z >= v*(x-bar) - (v*(x-bar) - v_lo)(sum_{J1}(1 - x_j) + sum_{J0} x_j); monotone and strengthened
  monotone cuts, pp. 29-30.
- Branch and check, section 4.2, pp. 62-63; subproblem relaxation in the master, section 4.6,
  pp. 73-75: "Experience teaches that it is often an essential component of a successful LBBD
  application."

Use for us: Question 6.

### 18. Hooker, "Logic-based Benders Decomposition for Large-scale Optimization", arXiv 1910.11944v1 (.tex source, book chapter). [C]

Read: main.tex sections 1-6 (through "Large-Scale Case Studies"), the survey skimmed.

Same theory as source 17 (inference dual, B_x-bar(x-bar) = v*, branch and check, analytic cuts,
subproblem relaxations for job assignment and scheduling). One statement relevant to certificates
(section "Large-Scale Case Studies"): when the master is solved suboptimally, "the optimal values
obtained from the master problem are no longer valid lower bounds", and suboptimal subproblem
solutions "can result in non-valid Benders cuts". So an LBBD bound is valid only from an optimally
solved master and exact (or dual-certified) subproblems.

### 19. Heching, Hooker and Kimura, "A Logic-Based Benders Approach to Home Healthcare Delivery", preprint, March 2018 (homeHealthPost.pdf). [C]

Read: sections 1, 4-8 (pp. 1-2, 7-14), computational sections skimmed.

- Master assigns patients to aides (MILP), subproblem decouples into per-aide CP scheduling;
  strengthened nogood feasibility cuts (section 5); branch and check (section 7); subproblem
  relaxations: time-window, assignment, multicommodity-flow (section 8).
- p. 11, cost-minimising variant: the optimality cut is printed as
  "z_i >= z_i* sum_k sum_{j in P_ik} (1 - y_ijk)". As printed this is not the usual nogood form (it
  is 0 when the same patients are assigned, not z_i*); the stated meaning ("imposes the lower bound
  z_i* on the cost of aide i if the same patients are assigned") matches
  z_i >= z_i*(1 - sum_k sum_j (1 - y_ijk)). Treat the printed form as a typo.

Use for us: a pattern (master chooses assignments, subproblems decouple). Our analogue (master: halves,
subproblem: matching) does not decouple; see Question 6. Not relevant beyond the pattern.

### 20. Coban and Hooker, "Single-facility scheduling by logic-based Benders decomposition", Ann. Oper. Res. 210 (2013) 245-272, DOI 10.1007/s10479-011-1031-z. [L, C]

Read: pp. 245-252 closely (sections 1-4), the cut sections 5-7 skimmed.

- Section 3, pp. 248-249: inference dual and Benders cut v >= B_x-bar(x) with B_x-bar(x-bar) = v*;
  master (5) value is a lower bound.
- Decomposition by time segments: the master assigns jobs to segments of the horizon, subproblems
  schedule each segment; strengthened nogood and analytic cuts for feasibility, makespan, tardiness
  (sections 5-9).

Use for us: the only source that splits a problem by time blocks, but its blocks partition the jobs.
In our problem a time block does not partition anything: every block sees the whole design. See
Part 2, direction P, for why time-block decomposition gives nothing between the LP and the optimum.
Not directly relevant.

### 21. Schiebinger, Wainwright and Yu, "The geometry of kernelized spectral clustering", Ann. Statist. 43(2) (2015) 819-846, DOI 10.1214/14-AOS1283 (arXiv 1404.7552v3). [G]

Read: abstract, introduction, statements of Theorems 1-2 (sections 3.2-3.3); proofs skimmed.

Population and finite-sample guarantees for label recovery by normalised-Laplacian spectral clustering
of mixtures. The bibliography lists Donath and Hoffman (1973), "Lower bounds for the partitioning of
graphs" (an eigenvalue lower bound for size-constrained graph partitioning; cited, not checked at
origin). Not relevant: recovery guarantees under separation, no lower bound on a cost.

### 22. Awasthi and Sheffet, "Improved Spectral-Norm Bounds for Clustering", APPROX/RANDOM 2012, LNCS 7408, pp. 37-49. [G]

Read: abstract, introduction, statements of Facts 1-3 and Theorems 1-4; proofs skimmed.

Recovery under a proximity / centre-separation condition; Theorem 2: the clustering found has k-means
cost at most (1 + O(1/c))||A - C||_F^2. All upper bounds on the cost of an algorithm's output under
separation assumptions. Not relevant.

### 23. Macgregor and Sun, "A Tighter Analysis of Spectral Clustering, and Beyond", ICML 2022, PMLR 162. [G]

Read: sections 1-4 statements, section 5 skimmed.

- Lemma 2.1 (Lee et al. 2014; cited, not checked at origin), p. 2: higher-order Cheeger inequality
  lambda_k/2 <= rho(k) <= O(k^3) sqrt(lambda_k), rho(k) the k-way expansion. Theorems 1-4: structure
  theorem and misclassification bounds under a spectral-gap condition Upsilon(k).

Use for us: lambda_k/2 <= rho(k) is a spectral lower bound on a partition objective, but for graph
expansion, not for our between-halves cost. Not relevant.

### 24. Mun, Dubey and Fan, "Iterative Exploration-Driven Sparse SDP Clustering via Thompson Sampling", arXiv 2505.20478v5 (.tex source). [G]

Read: abstract, sections 1-2 (SDP K-means, subset SDP, Theorem theorem:separation_condition),
section 3 overview; proofs skimmed (they contain dual-certificate lemmas for exact recovery).

Statistical exact-recovery and minimax separation results for the Peng-Wei SDP with feature selection.
No lower bound on a combinatorial cost. Not relevant.

### 25. Chumpitaz-Flores, Duong, Mao and Hua, "PASS: Certified Subset Repair for Classical and Quantum Pairwise Constrained Clustering", arXiv 2601.20157v2 (.tex source, UAI 2026 class file). [C]

Read: abstract, introduction, content/1_Method_subset.tex (certified repair), appendix B headings.

- Lemma lem:repair_list_main: repair restricted to a reveal set S is equivalent to list colouring
  G[S]. Theorem thm:local_slack_main: if min_i |L_i| >= degeneracy(G[S]) + 1 a repair exists and the
  greedy trace is a checkable certificate. Appendix B: lower bounds on "minimum reveal cost".

Use for us: the certificates concern cannot-link feasibility, not the SSE objective. Not relevant.

---

## Part 2. Map to the search directions

(G) Geometry of W(groups) - W(halves). The spectral bound (sources 9, 11) applies and is closed form,
but it is a relaxation of the Peng-Wei pair SDP already measured 60-73% below the optimum, and it is
identically 0 when the market Gram matrix has nullity at least k on the subspace orthogonal to 1.
A bound of the form min W(groups) - max W(halves) is useless (the max over halvings is large). Any
use of the W form must carry the per-group weight (p+q)/(pq) (identity check above). Nothing in the
sources gives a tight relaxation of a difference of two clustering costs.

(P) Projection / decomposition over directions of R^T. Deterministic facts: for an orthogonal
projector Pi, c_G(A) >= c_G(Pi A) for every group and split, so OPT(A) >= OPT(Pi A); for
Pi_1 + Pi_2 = I, c_G(A) >= c_G(Pi_1 A) + c_G(Pi_2 A) (min of a sum >= sum of mins over splits),
so LP(A) >= LP(Pi_1 A) + LP(Pi_2 A): splitting the directions weakens the LP. Lagrangian
decomposition with one copy of the design per direction block (or per time block, coordinate
projections) has, by Guignard-Kim Corollary 3.4 (p. 219) / Guignard 2003 Theorem 7.1 (p. 168), value
min c'x over the intersection of the copies' convex hulls; every copy has the same feasible set (all
designs), so the intersection is conv(designs) and the dual equals the optimum, but every subproblem
is the full design problem with an arbitrary linear objective c^B + lambda_B. With LP subproblems the
dual is the column LP. Without multipliers the bound sum_B OPT_B is valid but each OPT_B is still a
hard design problem, and in one dimension number partitioning has near-zero optima. Random projections
(source 11) give only high-probability statements. Direction P has no candidate in these sources.

(L) Lagrangian decomposition / alternative dualizations. By Guignard-Kim Corollary 3.10 (p. 221) a gain
over the column LP needs two subproblems, neither with the Integrality Property. Candidates checked:
(i) cover rows split by market blocks: the "overlapping blocks" relaxation of the roadmap (measured,
11%). (ii) halves coupling (copy y_H = sum_H' z_HH'): the halves-partition subproblem (singletons and
pairs at Q = 2) lacks the Integrality Property (a triangle at 1/2 is a fractional vertex), the matching
subproblem has it once odd-set rows are included, so the LD value is the column LP plus odd-set
inequalities, which the roadmap measured ("adds only odd-set inequalities"). (iii) time or direction
blocks: see P. No unmeasured dualization in the sources promises a gain.

(C) Valid inequalities and Benders cuts. From the sources: SOS-SDP's pair / triangle / clique families
(source 8) are pair-space cuts; Hooker's cuts (sources 17-20) give an algorithm whose bound is the
master's, valid only with an optimally solved master (source 18). A family suggested by Question 1's
symmetry reduction (my inference, not in the sources): valid inequalities of the convex hull of
design co-membership pairs (S same-half, C same-group), lifted to group space as
sum_G (sum_{ij in G} alpha_ij[G]) x_G <= beta. Triangle inequalities on either partition are satisfied
by every column-LP point (each group containing the middle market contributes at most 1, and those
groups' weights sum to 1), but inequalities whose right-hand side does not decompose market by market
(clique-partitioning 2-partition inequalities, for example) can be violated by LP points. Whether they
cut the cancelling LP solutions, and whether they reduce to rank-1 roundings of the cover rows, is
unmeasured.

(D) Discrepancy, number partitioning, vector balancing. Sources 13-16 and 15's eigenvalue bounds are
upper bounds on achievable discrepancy, or lower bounds on hereditary / linear discrepancy (max over
sub-instances or shifts). None lower-bounds the balance achievable on the given instance, except the
orthogonality / minimum-eigenvalue identity in Spencer's Theorem 19 Proof 2 (p. 703), which leads to
the dominated Ky Fan bound. Charikar et al. (via Bansal p. 3) is a hardness result against cheap tight
lower bounds for set-system discrepancy. No vector Karmarkar-Karp bound appears in any source.

(S) Strengthening the Lagrangian dual. Guignard 2003 section 11 (pp. 190-193): dualized cuts that the
current intersection already satisfies cannot help; kept cuts help only by shrinking the integer hull
of the kept constraints. The current Lagrangian (cover rows dualized, kept row sum x >= k) has the
Integrality Property, so its bound is the LP (Corollary 5.1, p. 158). Keeping a surrogate such as
sum |G| x_G = n changes almost nothing (the LP satisfies it and the knapsack hull with many small items
is close to its LP); keeping the exact cover of a block of markets is the measured block relaxation.

(Q) Copositive / CP / RLT / binary SDP. Burer (source 1) makes any binary assignment formulation exact;
the computable DNN relaxation does not beat the column LP in the market-assignment lift (Question 1);
in the group lift it contains RLT-2. Anstreicher 2009 (source 4): for this formulation "SDP+RLT" is the
DNN. Kronecker constraints (source 5) and binary SDP outer approximation (source 7) are not
node-affordable. The eigenvector disjunctive cuts (source 6) are a valid way to cut the LP image in
the DNN, at the cost of one SDP per cut.

---

## Part 3. Answers

### Q1. Burer (2009): the theorem, its conditions, and whether the column-LP image survives the squared equalities

The theorem. For (P) min x'Qx + 2c'x s.t. a_i'x = b_i (i = 1..m), x >= 0, x_j in {0,1} (j in B),
under the key assumption (1), p. 481, "x in L => 0 <= x_j <= 1 for all j in B" (L the linear part,
equations only), the CPP (C), p. 482,

    min Q.X + 2c'x  s.t.  a_i'x = b_i,  a_i'X a_i = b_i^2  (i = 1..m),  x_j = X_jj (j in B),
    [1 x'; x X] completely positive,

satisfies Theorem 2.6, p. 484: opt(C) = opt(P), and an optimal x* of (C) lies in the convex hull of
optimal solutions of (P). If Feas(P) is bounded, Feas+(P) = Feas+(C) (Corollary 2.5). The squared
equalities enter through Lemma 2.2, p. 483: with a CP decomposition [1 x'; x X] = sum_k (zeta_k; z^k)
(zeta_k; z^k)', the pair "b_i = sum zeta_k a_i'z^k" and "b_i^2 = sum (a_i'z^k)^2" forces equality in
Cauchy-Schwarz, so every z^k/zeta_k satisfies all equations; x_j = X_jj then forces binarity
(Lemma 2.3). Under psd alone the same squared rows put (b_i; -a_i) in the null space of the lifted
matrix (p. 487), which implies X a_i = b_i x and a_k'X a_i = b_i b_k for all i, k: the products of
every equation with every variable (the RLT equality products).

A formulation of PANGEO. Fix a single group shape first: all groups have 2h markets split h|h (so
N = n/(2h) groups). Variables x_{i,g,s} in {0,1}: market i in slot g = 1..N, side s in {a, b}.
Equations: cover rows sum_{g,s} x_{igs} = 1 (each i); side sizes sum_i x_{igs} = h (each g, s).
Objective: sum_g ||sum_i A_i (x_{iga} - x_{igb})/h||^2, a psd quadratic form; the min over splits
is taken by the optimisation over sides. The key assumption holds: the cover rows with x >= 0 give
x_{igs} <= 1. L is bounded, so Corollary 2.5 applies; condition (8) holds with y = (1/n) on the cover
rows, so Theorem 3.1 (reduced form) applies too. The CPP is exact.

The column-LP image. Take a column-LP solution x_G (all groups of shape 2h, each with its cheapest
split). Define, for markets i, j, S_ij = sum of x_G over groups with i, j on the same half,
O_ij = sum over groups with i, j on opposite halves, D_ij = 1 - S_ij - O_ij (>= 0 because
S_ij + O_ij <= sum_{G ni i} x_G = 1). Put x_{igs} = 1/(2N), and X equal to S_ij/(2N) for the same
slot and side, O_ij/(2N) for the same slot and opposite sides, D_ij/(2N * 2(N-1)) for different slots.
This is the moment matrix a uniformly random relabelling of slots and sides would give if the LP point
were a design. Checks (my derivation):

- Nonnegativity: all entries >= 0. Diagonal: S_ii = 1 gives X_jj = x_j. O_ii = D_ii = 0 (a market
  is in one position).
- Linear rows: cover rows hold; side sizes hold (n/(2N) = h).
- Squared rows and all equation-times-variable products (X a = b x): for a cover row i and any
  position of j, the entries sum to (S_ij + O_ij + D_ij)/(2N) = 1/(2N) = x; for a side-size row of
  (g, s) and j at (g, s): sum_i S_ij/(2N) = h/(2N) (each market's half has h members in every
  group); j at (g, other side): sum_i O_ij/(2N) = h/(2N); j in another slot:
  sum_i D_ij/(2N * 2(N-1)) = (n - 2h)/(4N(N-1)) = h/(2N). All hold, so every a_i'X a_k = b_i b_k
  holds as well.
- PSD: the matrix lies in the algebra spanned by I, P (same slot, other side) and R (other slot) on
  the 2N positions, tensored with n x n blocks. On the all-ones position vector the block is
  (S + O + D)/(2N) = J/(2N), which with the border (1, x) is rank one, psd. On side contrasts:
  (S - O)/(2N) = (1/(2N)) sum_G x_G sigma_G sigma_G' (sigma_G = +-1 on the halves), psd. On slot
  contrasts: (S + O - D/(N-1))/(2N) = (N/(N-1))(C - J/N)/(2N) with C = S + O = sum_G x_G 1_G 1_G';
  C 1 = 2h 1 = (n/N) 1, so C - J/N is 0 on 1 and equals C (psd) on its complement. psd.
- Cost: sum over slots of the lifted quadratic = (1/h^2) <G, S - O> = sum_G x_G
  ||m_a(G) - m_b(G)||^2, the LP objective.

Conclusion for one shape: the image is feasible for the DNN relaxation of Burer's (C) (and for the
Section 5 SDP with all products a_i'X a_k = b_i b_k, and for every level-1 RLT product, which here
follow from psd, the squared rows and X >= 0) at the LP's cost. So DNN <= column LP: the DNN cannot
beat the column LP. Burer's squared design-level equalities do not exclude the image: the
different-slot block D = J - S - O absorbs them, because the LP satisfies each cover row on average.
Since Corollary 2.5 makes the CP set exactly the convex hull of design lifts, and the LP is below the
optimum, the image is DNN but not CP: all the gap sits in the difference between the CP and DNN cones.
After averaging over the slot and side permutations (which preserves feasibility and cost), the CP
feasible set becomes the convex hull of design co-membership triples (S, O, D), so a copositive cut that
separates the image is, in pair space, a valid inequality for the convex hull of designs. That is the
polyhedral question in direction C again, not a shortcut around it.

What I could not conclude. (a) Mixed shapes (groups of 2..2Q, unequal splits 1|2 etc., pairs, triples
and quadruples together): the formulation needs slot activation variables y_g with y_g + s_g = 1 and
side sizes p y_g, q y_g, and the LP's shape counts are fractional, so the image needs cross-shape and
y-y blocks that I did not construct. Not verified either way. (b) For a fixed integer shape vector
(number of groups of each shape) the DNN might exceed the column LP restricted to that vector; not
examined. A numerical check settles both: build Burer's DNN for the slot formulation on 12-16-market
instances with Q = 2 and compare with the column LP. (c) The formulation matters. Apply Burer to the
column formulation itself (binary x_G, cover rows, sum x_G - t = k): the squared cover rows with
X >= 0 force X_{GG'} = 0 for groups that share a market, and the null-space consequence
sum_{G ni i} X_{G,G'} = x_{G'} is exactly "multiply each cover row by each kept group", the RLT-2
pair relaxation of the roadmap (Sherali and Lee's SPP_1). So the DNN in the group lift is at least as
strong as RLT-2 (63.3% of the gap closed at 40 markets, all of it at 20 markets Q = 4, per the
roadmap), with an extra psd condition on the pair matrix, and at least as expensive (one RLT-2 LP took
2.3 hours at 40 markets). The phase 3b image argument is a statement about lifts of degree two in the
market-assignment variables; a group variable is a monomial of degree up to 2Q in those variables,
and that degree is what the strong relaxations use. Small principal minors (2x2, 3x3) of the group-lift
moment matrix add nothing over RLT (Anstreicher 2009 Theorem 3 at n = 2), so the psd gain there, if
any, is global.

Does the DNN of Burer's CP beat the column LP? In the market-assignment lift, no (proved here for a
single shape, open for mixed shapes). In the group lift, yes, by containing RLT-2, at RLT-2's cost or
more. Neither gives a node-affordable improvement.

### Q2. Guignard and Kim (1987) and Guignard (2003): LD bound versus the two LR bounds

- Guignard and Kim, Theorem 3.1 (Guignard 1984b), p. 217, for the maximisation (P) with copy y = x
  and compact FS(P'): with v0 optimal for (R) (dual of Ax <= b), u0 = v0 A, and (x0, y0) optimal in
  (LDu0), "V(LRv0) - V(LDu0) = v0(b - Ay0)" and "V(D) <= V(R)". The same holds against the other
  relaxation by symmetry (Glover and Klingman 1984 and Jornsten et al. 1985 independently, p. 218).
  So for a minimisation the LD bound is at least the maximum of the two LR bounds.
- Primal form, Corollary 3.4, p. 219: V(D) = max{fx : x in Co{Ax <= b, x in Y} cap Co{Cx <= d,
  x in X}}.
- When equal, Corollary 3.10, p. 221: if either subproblem has the X-convexity (Integrality) Property,
  V(D) equals the stronger of the two LR bounds (Theorem 3.6 and Corollaries 3.7, 3.8, p. 220 for the
  Y-convex case, which also gives complementary slackness v0(b - Ay0) = 0). Strict improvement
  therefore requires that neither subproblem have it; it is not guaranteed even then. Sources of a
  gain (p. 218): slack b - Ay that complementary slackness does not kill, and multipliers outside the
  cone {vA, v >= 0}. Example 3.4, pp. 222-223: LD 4.5 against LR bounds 5.84 and 6.6 (optimum 4).
- Guignard 2003, Theorem 7.1, p. 168 (minimisation form): v(LD) = min{fx : x in Co{x in X : Ax <= b}
  cap Co{x in X : Cx <= d}}. Corollary 7.1, p. 168: one subproblem with the Integrality Property gives
  the better LR bound; both give v(LP). The base results: Theorem 5.1 (Geoffrion), p. 157, and
  Corollary 5.1, p. 158.

For PANGEO (Part 2, L): the candidate decompositions either have a subproblem with the Integrality
Property, coincide with measured relaxations (market blocks; halves plus matching), or, for time or
direction blocks, have identical feasible sets in every copy, which makes the dual the optimum with
every subproblem as hard as the original.

### Q3. Anstreicher (2009, 2016, 2022): which RLT and SDP combinations dominate which

- J. Glob. Optim. 2009. The relaxations nest by construction: SDP+RLT is contained in SDP and in RLT.
  Theorem 1 (p. 476) and Theorem 2 (p. 477): for two variables on the box, psd of the 3x3 principal
  submatrix removes 75% of the RLT region's volume; volume does not predict bound quality (p. 477).
  Theorem 3 (p. 479, from Anstreicher and Burer): for n = 2 on the box, psd + RLT is the convex hull.
  Table 1 (p. 480): SDP+RLT gaps an order of magnitude below SDP, which are an order of magnitude
  below RLT, at about 200 times the cost. Equalities: RLT multiplies each equation by each variable
  (p. 473), SDP squares each equation (p. 474).
- Kronecker 2016: K(x, X) psd from G(x) x H(x) psd (Proposition 1, p. 2) generalises RLT (Example 1)
  and SOC-RLT (Example 2); KSOC implies all SOC-RLT cuts from supporting hyperplanes (Lemma 1, p. 3),
  and the paper reports cases where it is strictly stronger (computationally, not by theorem).
- Eigenvector branching 2022: no dominance theorem; Proposition 2.1 (pp. 3-4) gives a valid
  disjunction and Lemma 3.1 (p. 11) a valid cut for the convex hull of rank-one solutions.
- For a quadratic objective over binary assignments with equality constraints: psd plus the squared
  equalities implies the RLT equality products (Burer p. 487), x_j = X_jj encodes binarity, and X >= 0
  together with the cover equalities implies the bound-factor products X_{p,q} <= x_q and
  X_{p,q} >= x_p + x_q - 1 (both are sums of nonnegative entries once 1 - x_p is replaced by the sum
  of the other positions of the same market). So SDP+RLT = DNN with squared equalities, and Q1 applies.

### Q4. Discrepancy sources: any lower bounds usable on our cost

- Spencer 1985: Theorem 1 (p. 679) and the rest of the existence results are upper bounds. Theorem 19
  (p. 703) shows Theorem 1 is best possible; its Proof 2 is the one instance-specific lower bound: for
  orthogonal v_j, ||sum eps_j v_j||^2 = sum ||v_j||^2 for every sign vector, and in general
  ||sum eps_j v_j||^2 >= lambda_min(V'V) ||eps||^2.
- Lovasz-Spencer-Vesztergombi determinant bound (stated in Larsen, intro, thm:determinantbound;
  cited, not checked at origin): herdisc(A) >= max_k max_{k x k B} (1/2)|det B|^{1/k}.
  Larsen's eigenvalue bounds (thm:eigenInfty, cor:l2eigen) and l2 determinant bound
  (thm:l2determinant, via linear discrepancy and a volume argument). All bound herdisc or lindisc,
  maxima over sub-instances or shifts, so they certify that some sub-instance is hard and do not bound
  the given instance's discrepancy.
- Bansal 2010, p. 3: hervecdisc <= herdisc (the SDP relaxation is a lower bound, the measured-weak
  direction); Charikar et al. hardness (cited): distinguishing 0 from Omega(sqrt(n)) is NP-hard.
- Bansal-Jiang-Meka 2022: upper bounds only; the "lower bound" in Corollary 1.4 is about quantum
  random access codes.
- Usable for PANGEO: only the eigenvalue identity, which aggregates to the Ky Fan bound (source 9),
  dominated by the phase 3b SDP and zero when T is small compared with n - k.

### Q5. Clustering bounds and size constraints

- Zha et al. 2001, (4), PDF p. 3: min_Pi ss(Pi) >= sum_{i=k+1}^{min{m,n}} sigma_i^2(A), from Ky Fan
  (PDF p. 3); valid for any partition into k clusters; A may be replaced by A - ae' (PDF p. 4). Same
  bound in Liberti-Manca Remark 4.11, p. 103, via Eckart-Young.
- Size constraints: SOS-SDP uses the maximum cluster size n - k + 1 as the diagonal lower bound
  Z_ii >= 1/(n - k + 1) in the clique inequalities (8), Lemma 2.4, p. 8. In the Peng-Wei form
  Z_ii = 1/|cluster of i|, so size bounds s_min <= |C| <= s_max become 1/s_max <= Z_ii <= 1/s_min
  (my inference from the form, not a statement in the source). Aloise-Hansen-Liberti fix the count
  through sum z_t = k (or <= k with covering), p. 199; sizes enter only through the columns admitted.
  Liberti-Manca treat cardinality as a generic side constraint in the MINLP (section 2.3.1,
  pp. 87-89). Tang et al. impose an exact size multiset heuristically (Theorem 1, p. 1592, TU of the
  assignment block).
- Weakness with many clusters: SOS-SDP p. 29 (quoted in source 8 above).
- Random projections (Liberti-Manca Theorem 4.2, p. 98; Theorem 4.12, p. 103): "with high
  probability" approximation guarantees only; not a valid lower bound. The deterministic statements
  in that paper are the norm sandwich (19)-(21), p. 95, and Remark 4.11.

### Q6. Logic-based Benders: the cut and a split for PANGEO

The cut (Hooker 2024, section 2.3, p. 14): z >= B_x-bar(x) with (B1) B_x-bar(x) <= f(x, y) for every
feasible (x, y, w) and (B2) B_x-bar(x-bar) = v*(x-bar); the master value z^k is a lower bound in every
iteration (Lemma 2.2, p. 15) if the master is solved to optimality (source 18). Classical form
(section 2.4, p. 18): z >= f(x) + u-bar(b - g(x)). Simple optimality nogood (3.2), p. 27.

Split 1: master chooses the groups, subproblem chooses splits. The subproblem decouples by group and
is solved by enumeration; the cut z_G >= c_G x_G is the column formulation. Nothing gained.

Split 2: master chooses halves, subproblem matches them (Edmonds). Master: y_H in {0,1} for candidate
halves (|H| <= Q), sum_{H ni i} y_H = 1, plus a count row and Benders cuts. Subproblem SP(y-bar):
min sum w_HH' z_HH' over pairs of disjoint halves with w_HH' = ||m_H - m_H'||^2, degree rows
sum_{H'} z_HH' = y-bar_H, count row sum z >= k, and odd-set rows sum_{e inside U} z_e <= (|U| - 1)/2
for odd sets U of halves, z >= 0. The odd-set rows are valid for every matching whatever y is, and with
them the LP is integral for integral y-bar (perfect matching polytope on the chosen halves; edges at an
unchosen half are forced to 0). y enters only the right-hand side, so an optimal dual (pi-bar for degree,
mu-bar >= 0 for odd sets, sigma-bar for the count) stays dual-feasible for every y, and the classical cut

    z >= sum_H pi-bar_H y_H - sum_U mu-bar_U (|U| - 1)/2 + sigma-bar k

satisfies (B1) and (B2). Infeasible y-bar (odd number of halves, too few groups) gives a Farkas cut
u-bar(b - g(y)) <= 0, or the simple nogood (3.1). Subproblem relaxation for the master (section 4.6):
z >= (1/2) sum_H y_H min_{H'} w_HH' (each chosen half pays half of its cheapest partner), valid and weak
under cancellation.

What it gives: with the master's integrality relaxed, the Benders reformulation's LP is the LP over
(group, split) columns plus odd-set rows, which the roadmap measured as the column LP plus rank-1-type
odd-set cuts. With integrality kept, the master value is a valid and possibly much stronger lower bound
at every iteration, but each master is a MIP over halves; branch and check (section 4.2, pp. 62-63)
turns it into the halves tree of phase 3b, which never reached a leaf. Split 2 is an algorithm whose
root bound equals what was measured, not a new bound.

### Q7. Other directly usable items

1. SOS-SDP Theorem 4.3 (p. 15): turns an approximately solved SDP into a rigorous lower bound from any
   dual point plus an eigenvalue bound on the feasible set (Lemma 4.1, p. 15). This is how any SDP-based
   bound here can meet the "certificate checkable in exact arithmetic" bar.
2. Burer p. 487: (C) never has an interior, nor does any SDP relaxation of it; solve the reduced form
   (C') of Theorem 3.1 (condition (8), p. 485, holds for cover rows) or eliminate the null space before
   calling an interior-point solver.
3. The group-lift observation (Q1(c)): Burer's DNN on the column formulation is RLT-2 plus psd of the
   pair matrix. Any cheaper approximation of RLT-2 (the roadmap's target) can use the DNN as its upper
   reference; psd of small minors adds nothing over RLT (Anstreicher 2009 Theorem 3).
4. Eigenvector disjunctive cuts (Anstreicher 2022 Proposition 2.1 and Lemma 3.1) on the
   market-assignment DNN: a valid separation scheme for cuts that remove the column-LP image. Each cut
   costs an SDP, so as a node bound it is out of reach; as a way to discover which pair-space
   inequalities cut the cancelling LP solutions it is usable offline.
5. The identity weighting (top of this digest): c_G = ((p+q)/(pq))[W(G) - W(a) - W(b)].
6. Guignard 2003 section 11 (pp. 190-193): before measuring a cut inside a Lagrangian, check that it
   shrinks the integer hull of the kept constraints; a dualized cut that the LP intersection satisfies
   changes nothing.

---

## Part 4. Checks not made

- Results cited by the sources and not checked at their origin: Anstreicher and Burer (Theorem 3 of
  source 4), Sherali-Adams Remark 8.1 (source 4, p. 473), Saxena-Bonami-Lee (source 6), Theorem 9 of
  de Roux et al.'s [de2023integrality] (source 7), Jansson et al. (source 8), Vershynin Prop. 9.3.2
  and Boutsidis et al. (source 11), Lovasz-Spencer-Vesztergombi, Chazelle-Lvov, Matousek-Nikolov-Talwar
  (source 15), Charikar et al. (source 14), Lee et al. (source 23), Donath-Hoffman (source 21),
  Povh-Rendl and Bomze et al. (source 1, section 4).
- Guignard 2003: the file holds pp. 151-200 only; pp. 201-228 of the issue were not available.
- Zha et al. 2001: no printed page numbers; PDF pages given.
- Larsen (source 15) and the other .tex sources were not compiled; theorem numbers for Larsen are by
  label and by order in the source.
- Kronecker 2016 and eigenvector branching 2022 are manuscripts; their published versions and page
  numbers were not checked.
- Hooker 2024: chapter 5 (applications) and sections 3.3-3.8, 4.3-4.5, 4.7-4.9 not read. Coban-Hooker
  sections 5-9 and the home-healthcare computational sections skimmed only.
- Schiebinger et al., Awasthi-Sheffet, Macgregor-Sun, Mun et al., PASS: statements read, proofs not.
- Question 1's single-shape derivation (moment matrix, psd by the I/P/R decomposition, identities,
  cost) was done by hand and not checked numerically. Mixed shapes and the fixed-shape-vector variant
  were not worked out. The suggested test: Burer's DNN on the slot formulation against the column LP on
  12-16-market Q = 2 instances.
- The group-lift claim (Burer's DNN on the column formulation contains RLT-2) follows from Burer's
  null-space argument and was not checked numerically.
- The weighting identity c_G = ((p+q)/(pq))[W(G) - W(a) - W(b)] is the standard decomposition; it was
  not checked against `bound_search.py` or `inst.cost`.
