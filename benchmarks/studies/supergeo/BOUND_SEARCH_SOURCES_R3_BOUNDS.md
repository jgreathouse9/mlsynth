# Digest A: round-3 sources for the PANGEO lower-bound search

Prepared for `benchmarks/studies/supergeo/BOUND_SEARCH.md` (round 2 directions). Does not
repeat `BOUND_SEARCH_SOURCES.md`. PDFs read with `pdftotext` (with and without `-layout`), the
arXiv source read as .tex (not compiled, so no page numbers). Page numbers are the printed journal
pages. Where a page was inferred from the running headers of the extracted text, the record says
so. No code from the sources was run.

Notation for our problem. Markets 1..n; a group G (2 to 2Q markets) has cost c_G; design = exact
cover by groups, at least k groups. Column LP: min c'x, sum_{G ni i} x_G = 1, sum x_G >= k, x >= 0.
Root Lagrangian multipliers (pi, sigma), reduced cost rc_G = c_G - pi(G) - sigma, bound L. Survivors:
groups with rc_G <= UB - L. "Cluster bound" = round 1 `dw/cand_dw.py`: exact cover kept on a subset
S, other cover rows dualized, 2^|S| DP over traces, Dantzig-Wolfe multipliers.

---

## Part 1. Core papers

### 1. Christofides, Mingozzi and Toth, "State-space relaxation procedures for the computation of bounds to routing problems", Networks 11(2) (1981) 145-164

Read: whole paper. The recursions are images in the PDF; `pdftotext` lost every displayed
equation, so equation contents below are reconstructed from the surrounding prose and are flagged.

- The construction (section II.A, pp. 147-148). A DP over states s with transitions; a mapping
  g(.) onto a smaller space; the relaxed recursion (4)-(5) keeps, for each relaxed state, the
  minimum over its preimages; (6) states that the relaxed value is a lower bound on the exact one
  for every state (p. 148; inequality itself not legible, the prose "From the above it is clear
  that ... (6) above can produce bounds" is). Two usefulness conditions (p. 148): (i) the preimage
  set F^-1 is easy to compute, (ii) the inner optimisation is over a small domain. Remark, p. 148:
  "redundant state-space definitions can lead to better state-space relaxations and hence better
  bounds".
- Separable mappings (section II.B-C, pp. 148-151): g(S) = |S| (n-path), g(S) = sum_{i in S} q_i
  with integer weights q_i (q-path, (B) p. 150), (|S|, q(S)) ((C) p. 150), two or r weight vectors
  ((D), pp. 150-152; "k cannot be much above 2 or 3" because the state count is the product of the
  weight totals, p. 151).
- Section II.D, pp. 152-153: 2-cycle elimination within the relaxed DP at no increase in state
  dimension (keep the best and the best-with-a-different-predecessor label).
- Section V.A, p. 157, Formulation 1 of the VRP: f(m, S) = min_{L subset S} [f(m-1, S-L) + u(L)]
  (this one is printed in text). That is the design-level DP for our problem with u(L) = c_L.
  Section V.B, pp. 159-161: relax S by g(S) = sum q_i and bound the cost of each relaxed piece.
- Section VI.A, pp. 161-162: Lagrangian penalties on vertices visited twice or not at all in the
  relaxed optimum, maximised by subgradient. Section VI.B, p. 162: "state-space ascent", choosing
  the weights q to maximise the bound (discontinuous in q, heuristic rules).
- Table II, p. 164: VRP root bounds 93.1-100% of the optimum, 10-25 customers.

Conditions. Any mapping g for which the relaxed transition structure contains the images of all
exact transitions gives a valid bound; Lagrangian penalties keep validity for any multiplier values.

Mapping to PANGEO.
- Round 1's cluster bound is exactly this construction: the lowest-uncovered-first DP over subsets
  of markets is Formulation 1; keeping the subset only on S and penalising the rest is a state-space
  relaxation (g(T) = T intersect S) plus the penalties of VI.A, with DW in place of subgradient.
- The q-path relaxation applied to the design DP: keep sum_G q(G) x_G = sum_i q_i (and
  sum |G| x_G = n, group count g) in the Lagrangian subproblem. With integer weights summing to
  Qbar the state count is n * Qbar * (k range) and the subproblem is a 0/1 multi-constraint knapsack
  over survivors. Prediction: close to 0 on the seasonal arms. At the LP duals every support group
  has rc = 0, and with thousands of zero-rc groups some subset hits any single weight total exactly,
  so the relaxed minimum stays at L unless the weights align with structure. The cardinality form
  g(S) = (count per shape) is the round-1 shape disjunction; it already shows the pattern (0 where
  the LP shape vector is integral).
- Directions served: scale the cluster bound (via the general SSR view, see experiment E1), combined
  bound (redundant state, p. 148: put the group count or shape counts into the cluster DP state).
- Dominated? The weighted q-path form is predicted dominated (by the argument above, not measured).
  The redundant-state remark is the theoretical basis for E3.

### 2. Righini and Salani, "New dynamic programming algorithms for the resource constrained elementary shortest path problem", Networks 51(3) (2008) 155-170 (online 2007)

Read: sections 1-7 and the conclusions; tables skimmed. Pages inferred from the running page
numbers in the extracted text.

- Section 5, p. 160: SSR maps (S, R, C, i) to (sigma, R, C, i), sigma = number of visited vertices;
  paths become non-elementary; 2-cycle elimination added.
- Section 7, pp. 164-165, decremental SSR (DSSR): a binary vector S-hat over a set Theta of
  "critical" vertices is kept in the label; elementarity is enforced on Theta only. Theta = empty is
  SSR, Theta = all is exact DP. Iterate: solve, add the vertices visited more than once in the
  optimum to Theta, re-solve; "eventually the algorithm provides the optimal solution ... without
  having recourse to branching". Algorithm 3, pp. 160-161. Independently developed by Boland et al.
  ("Space Augmenting Algorithm"), cited p. 156, not checked.
- Section 4.3, p. 159: bounded bidirectional search, extend labels only while a monotone critical
  resource is below half its range, then join.

Conditions. Valid at every iteration (each relaxed problem contains all elementary paths); exactness
only when the repeated set stops growing. The paper applies it to one path (pricing), not to a
set-partitioning master.

Mapping to PANGEO. DSSR is the growth rule for the cluster bound's S: after a DW solve, the markets
covered 0 or 2+ times in the Lagrangian subproblem's optimum are added to the hard set. The new
content relative to round 1 is not the growth rule but the observation that the cost of keeping a
market's row exact is set by how long it stays in the DP state, not by |S| (see E1): in a
lowest-first sweep a hard market leaves the state once passed, so the state is the hard frontier,
not 2^|S|. Directions: scale the cluster bound; bounded search (section 4.3) gives the half-way
join that halves the frontier per pass. Not dominated: never measured in this form.

### 3. Baldacci, Mingozzi and Roberti, "New route relaxation and pricing strategies for the vehicle routing problem", Oper. Res. 59(5) (2011) 1269-1283, DOI 10.1287/opre.1110.0975

Read: sections 1-4.5 and section 3 in full; section 5-7 skimmed. The e-companion (proof of
Theorem 1, CCG pseudocode) is not in the file.

- ng-route, section 2.3.1, p. 1272. Each customer i has a neighbourhood N_i (i in N_i, |N_i| <= Delta,
  e.g. the 8-10 nearest). Memory of a path P = (0, i_1, ..., i_k): eq. (7), Pi(P) = {i_r : i_r in
  N_{i_s} for all s = r+1..k} union {i_k}. Extension to j is forbidden iff j in Pi. State space
  (8)-(9), recursion (10), and bound (11): c(P) >= min over NG subset of V(P) intersect N(sigma(P))
  of f(NG, t(P), sigma(P)) for every elementary path P (p. 1272). "When N_i contains all customers
  ... f provide elementary least cost paths." The remark, p. 1272: DSSR and partial elementarity
  "are special cases of the relaxed state-space H", obtained with N_i = V-hat for all i.
- CVRP version (13)-(14), p. 1273: state (NG, q, i), NG subset of N_i.
- Section 3, pp. 1273-1274: generate the routes with rc <= z(ub) - LB, solve the reduced SP by MIP;
  if the route set is complete it is "optimal".
- Theorem 1, eqs. (16)-(17), p. 1274: for any penalties lambda (cover rows), mu <= 0 (fleet row),
  the vector u_i = q_i min_{l in R_i} [reduced cost of l] / [sum_{i in l} q_i] + lambda_i is a
  feasible dual of the LP (with the cut duals carried over). Proof in the e-companion, not read.
- wsr3 (weak subset-row), p. 1271: SR3 restricted to routes using an arc inside C, robust.

Conditions. ng bound (11) holds for any neighbourhood choice; it relaxes the pricing (route set
enlarged), so the master LP over ng-routes is at most the LP over elementary routes.

Mapping to PANGEO.
- As a pricing device it gives nothing: our columns are enumerated and elementary, so an ng master
  is at most L. The VRP gap closed by ng is the gap between non-elementary and elementary column LPs,
  which we do not have.
- As a design-level relaxation (the question asked). Treat the design as a sequence of groups. Memory
  after adding group G: Pi' = (Pi intersect N(G)) union G, with N(G) = intersection of N_j over
  members j (a conservative, valid version of eq. (7) for a block of visits). Forbid G if
  G intersect Pi nonempty. Every exact cover in every order stays feasible, so with Lagrangian
  penalties on all cover rows this is a valid bound for any multipliers. What it enforces: no market
  covered twice while it is remembered. It enforces nothing about markets covered zero times; that
  stays with the penalties. Its kept set is a local packing system, so by Geoffrion its Lagrangian
  dual is the column LP plus the packing-polytope inequalities of the remembered windows, which
  places it with the measured clique cuts (14% at the root). DP state size: per position the memory
  is a subset of N(G_last) union G_last, at most 2^(Delta + 2Q - 1) values per last group, times the
  coverage count n and group count; with free order the number of distinct last groups makes it
  impractical. The sweep form of E1 is the usable version: fix a market order, open each group at
  its first market, and the memory becomes a subset of the window ahead.
- Exactness "on all markets" in the ng sense is local and one-sided (no double cover inside a
  neighbourhood). Exactness with hard rows (each market covered exactly once) needs the market to be
  remembered every time it is covered before its turn; E1 states the condition.
- Theorem 1 (p. 1274) gives a node-affordable feasible dual from any penalty vector: one pass over
  the groups. Use in the tree after fixings, when re-solving the LP is too costly (bound weaker than
  the LP).
- Direction: scale cluster bound (sweep form), tree (Theorem 1 repair). The ng-local-packing form is
  predicted dominated by the measured clique-cut closure; not measured.

### 4. Pecin, Pessoa, Poggi and Uchoa, "Improved branch-cut-and-price for capacitated vehicle routing", Math. Prog. Comp. 9 (2017) 61-100, DOI 10.1007/s12532-016-0108-8

Read: sections 1-4.3 in full; 5-7 skimmed.

- (C, p)-SRC, eq. (13), p. 68: sum_r floor(p sum_{i in C} a_ir) lambda_r <= floor(p|C|), a rank-1
  Chvatal-Gomory rounding of the cover rows. Families used: |C| = 3, p = 1/2; |C| = 4, p = 2/3;
  |C| = 5, p = 1/3 and 1/2 (pp. 68-69).
- lm-SRC, eq. (14) and Algorithm 1, p. 69: coefficient computed by walking the route, resetting the
  state to 0 whenever the route leaves the memory set M; alpha(C, M, p, r) <= floor(p sum a_ir), with
  equality when M = all vertices. Algorithm 2, p. 70: the smallest M that keeps the violation.
- Why it keeps pricing tractable, section 4.1.1, p. 72: the cut's state lives only in labels ending
  in M(s), and only buckets in M(s) lose dominance; without SRCs a bucket has at most 2^(|NG(i)|-1)
  non-dominated labels.
- Section 4.1.4, p. 75: rollback of cuts that make pricing 100-1000 times slower.
- Section 4.2, pp. 76-77: fixing arc-load variables (i, j)^q by forward/backward label
  concatenation; fixes 95% of arc-load variables where arc fixing would not reach 80%.
- Section 4.3, pp. 77-79: route enumeration (Baldacci et al. 2008; Contardo's pool): enumerate all
  routes with rc < gap into a pool of up to 50M; from then on price by inspection, lift lm-SRCs to
  SRCs and add clique cuts freely; re-fix; MIP when the pool is small.

Conditions. lm-SRCs are valid for any M (they are weakenings of valid SRCs). Their purpose is only
pricing cost under labeling.

Mapping to PANGEO. Our pricing is by inspection from the start (all groups enumerated), which is the
regime of section 4.3 where Pecin et al. lift every lm-SRC back to its SRC. For an unordered group
there is no visit order, so the memory reset never fires and alpha = floor(p |G intersect C|): the
lm-SRC is the SRC. Rank-1 cuts are what we measured (2-9% at Q = 2, exact rank-1 separation 9%,
a quarter on the 20-market Q = 4 arm), and the elementary cuts of Pecin et al. 2017a (survey eq.
(34), pp. 958-959) are rank-1 CG cuts with multipliers ((|C|-1)/|C|, 1/|C|, ...), inside the same
closure. So lm-SRCs add nothing and limited memory is irrelevant here. The paper has no cut whose
coefficient depends on cost or on the paths (the round-2 "path-dependent" direction); none of the
core sources supplies one. The arc-load fixing idea transfers only as "fix on the finest variable",
and our group variables are already the finest (see Irnich below). Dominated: yes, by the measured
rank-1 closure.

### 5. Irnich, Desaulniers, Desrosiers and Hadjar, "Path-reduced costs for eliminating arcs in routing and scheduling", INFORMS J. Comput. 22(2) (2010) 297-313, DOI 10.1287/ijoc.1090.0341

Read: sections 1-4 in full, 5 skimmed.

- Fixing condition, section 3, p. 299: x_ij = 0 in every optimum if r_ij(pi) > UB - (dual bound).
- Proposition 1, p. 301: every optimal dual of the shortest path LP (8) has
  mu_i in [-l_i^->, l_i^<- - l_t^->] (forward and backward distances). Corollary 1, p. 301: the arc
  reduced cost is at most r-bar_ij = c~_ij + l_i^-> + l_j^<- - l_t^->. Proposition 2, p. 301: for
  an acyclic network the bound is attained by one optimal dual. Proposition 3, p. 302: not
  necessarily attained if cyclic. Proposition 4, p. 302: that dual gives the largest fixing lower
  bound lb_ij over all feasible duals.
- Proposition 5 and Theorem 1, p. 303: r-bar_ij = min_{P containing (i,j)} rc_P - min_P rc_P; an arc
  is eliminated if b + (pricing optimum) + r-bar_ij > UB, i.e. if every column using the arc has
  reduced cost above the gap. Remark after Theorem 1, p. 303: lb_ij is the Lagrangian bound of the
  problem augmented with x_ij >= 1. Proposition 6, p. 303: no master with coupling rows gives a
  larger arc reduced cost than r-bar.

Conditions. Integrality of the arc variables implies integrality of the path variables (Theorem 1);
Proposition 2 needs an acyclic network.

Mapping to PANGEO.
- Against our per-group fixing (rc_G <= UB - L): with all groups enumerated, the column is the finest
  variable, and fixing a compact variable (a market pair, a market-shape pair) means every group
  using it already has rc above the gap, so it fixes nothing per-group fixing does not. Per-group
  fixing is not dominated by path fixing.
- Two transfers that are new:
  (a) The bidirectional idea applied to the strong bound's own DP. For the cluster DP (or E1's
      sweep), forward values F(state) and backward values B(state) from one extra pass give, for every
      group G, lb_G = (penalty constant) + min over states where G can be opened of
      F(s) + c'_G + B(s after G), the strongest Lagrangian bound with x_G = 1 at those multipliers
      (the analogue of Proposition 5). Fixing on lb_G > UB uses the stronger bound, where current
      fixing uses L + rc_G. Cost about twice one DP solve. Serves "using a stronger bound in the
      tree".
  (b) Proposition 4's point that the reduced cost depends on which dual is used. Our LP is degenerate;
      fixing with max over a pool of dual vectors (the DW iterates, the shape-leaf duals, the
      cluster multipliers) of L(pi_t) + rc_G(pi_t) is valid and costs one pass per vector. Its limit
      is LP(x_G = 1) = c_G + LP(rest).
- Direction: tree. Not measured.

### 6. Grotschel and Wakabayashi, "A cutting plane algorithm for a clustering problem", Math. Program. 45 (1989) 59-96

Read: sections 1-4 in full, 5 skimmed.

- Theorem 3.2, pp. 64-65 (a summary of Grotschel and Wakabayashi 1987, whose proofs were not
  checked): on the clique partitioning polytope of K_n, (c) triangle inequalities are facets; (d) for
  disjoint nonempty S, T the 2-partition inequality x([S:T]) - x(E(S)) - x(E(T)) <= min{|S|, |T|}
  is valid, facet iff |S| != |T|; (e) 2-chorded cycle and (f) 2-chorded even wheel inequalities
  (their left-hand sides are images, not extracted).
- Section 5: triangle inequalities alone usually gave integral optima on their data.

Mapping to PANGEO. In co-membership variables y_ij = sum_{G ni i,j} x_G, a group with a = |G n S|,
b = |G n T| contributes ab - a(a-1)/2 - b(b-1)/2 = (a+b)/2 - (a-b)^2/2. Summing with the cover rows,
the [S, T] inequality reads sum_G x_G (a_G - b_G)^2 >= ||S| - |T||, and sum_G x_G (a_G - b_G) =
|S| - |T| with (a-b)^2 >= |a-b| on integers gives it. So every column-LP point satisfies every
2-partition inequality (my derivation; checked numerically: maximising the left-hand side over the
column LP, n = 9, Q = 2, 300 random (S, T), worst excess 7e-15). This closes the open item in
`BOUND_SEARCH_SOURCES.md` Part 2 (C), which said such inequalities "can be violated by LP points ...
unmeasured": they cannot. Triangles are implied too (that digest). Our cost is not linear in y
(it depends on the split), so the clique partitioning objective cannot represent it; the pair-space
SDP that does was measured at 60-73% below the optimum. Nothing new; dominated.

### 7. Vanderbeck, "On Dantzig-Wolfe decomposition in integer programming and ways to perform branching in a branch-and-price algorithm", Oper. Res. 48(1) (2000) 111-128

Read: sections 1-2 in full; 3 skimmed.

- Branching framework, section 2, pp. 117-118: partition the column set Q into Q-hat and Q \ Q-hat and
  branch on sum_{q in Q-hat} lambda_q <= floor(alpha) or >= ceil(alpha); the branching row's dual
  enters the reduced cost of the columns in Q-hat (eqs. (16)-(18)).
- Proposition 2, p. 118: if the master LP solution is not integral, some integer hyperplane (y, y0)
  on the column vectors has sum_{q: yq >= y0} lambda_q fractional.
- Proposition 3 and Lemma 1, p. 119: a set B of component bounds with |B| <= floor(log f) + 1 always
  exists (f = total fractionality). Subproblem modifications (19)-(20), p. 120. Corollary 1, p. 121:
  the same with binary columns. Proposition 4, p. 121: arc-flow branching on the DP network of the
  pricing problem.

Conditions. Any partition of the column set gives a valid disjunction; the propositions guarantee
existence only.

Mapping to PANGEO. The shape disjunction is this framework with Q-hat = "groups of split shape s"
(a partition by a column attribute, not by components). Generic component classes on our 0/1
columns are "groups containing I and avoiding J" (Corollary 1), i.e. Ryan-Foster co-membership;
those are already what a DFS over groups explores. Attribute classes that are integral in every
design and can be fractional in the LP: shape counts (round 1), total group count g, and counts of
groups meeting a subset T (sum_{G n T nonempty} x_G, the strengthened-capacity aggregate). A single
aggregate disjunction is a split disjunction, and on these aggregates the LP-plus-row children are
close to rank-1 rounding; predicted small at the root on the seasonal arms (not measured). Its use
is in the tree (record 8).

### 8. Vanderbeck, "Branching in branch-and-price: a generic scheme", Math. Program. 130 (2011) 249-294, DOI 10.1007/s10107-009-0334-1

Read: abstract, sections 7, 8, 10 in full; 3-6 skimmed.

- Node master (36)-(40), pp. 276-277: sum nu = R (identical subproblems), class lower bounds
  nu(G^k) >= L^k over nested classes. Definition 8 and Proposition 7, p. 277: marginal lower bounds;
  at most R non-redundant branching constraints (pigeonhole).
- Proposition 8, eqs. (43)-(44), p. 279: with the class bounds kept in the subproblem, the
  Lagrangian bound at duals pi is in closed form, theta(pi) = pi'a + sum_k Lbar^k zeta^k(pi), zeta^k
  the minimum reduced cost over class k and Lbar^k the marginal bounds (Lbar^0 = R - sum).
- Proposition 9 and Observation 9, p. 280: at convergence this is the Lagrangian dual of the
  disaggregated master (45)-(46) and is at least as tight as dualizing the branching rows.
- Proposition 10, pp. 283-284: for set partitioning masters the scheme yields 2 or 3 children and
  class bounds equal to 1 for classes with a setting-to-one bound. Observation 11, p. 286: dominates
  Ryan-Foster's intermediate and Lagrangian bounds under an "equivalent" set of constraints.

Conditions. Proposition 8 needs nested classes and a fixed column total R. For us: a leaf of the
g-disjunction fixes R = g; shape classes are disjoint (trivially nested).

Mapping to PANGEO, aggregate-count branching versus our shape disjunction.
- Root. For disjoint shape classes with exact counts n_s, the kept set {integer x >= 0 :
  sum_{G in s} x_G = n_s} has the integrality property, so the Lagrangian dual equals the LP with
  count rows, i.e. round 1's leaf bound with one multiplier per shape. Kept and dualized forms agree
  at the optimum; Proposition 8's form is stronger at any non-optimal pi and costs one pass:
  L_leaf(pi) = sum_i pi_i + sum_s n_s min_{G in s} (c_G - pi(G)). Nothing new for the root value.
- Tree. This is where the sources point (Costa et al., section 3.3.2, p. 960: branch "in priority on
  the number of vehicles used and branch on the arc-flow variables when this number is integer"; the
  location-routing BCP of Transp. Res. E 193 (2025) 103862, section 4.1, branches on vehicle counts
  "under different types" before arcs). Carrying the shape disjunction into the proof: make the first
  branching level the group count g, the second the shape vector (only for arms where it is
  fractional), and keep the count rows in every descendant node. Each subtree then has its own
  bound L_leaf >= L and its own reduced costs (with the shape duals), so its fixing threshold is
  UB - L_leaf and its survivor set is that of the leaf, not of the root. Proposition 8 evaluates a
  node bound at any pi without an LP. On the GeoLift arms (61-75% closed at the leaf level) every
  node in the surviving subtrees inherits that closure; on the seasonal Q = 2 arms the first level is
  a single child and nothing changes.

### 9. Costa, Contardo and Desaulniers, "Exact branch-price-and-cut algorithms for vehicle routing", Transp. Sci. 53(4) (2019) 946-985

Read: sections 1-3 in full, 4 skimmed.

Items not already in records 1-8:
- Section 3.1.2, p. 952: ng memory recursion (21)-(22), Pi(L') = (Pi(L) intersect N_j) union {j};
  Delta = 8 is the trade-off of Baldacci et al. 2011; Pecin et al. use 10-20; "better-tailored
  neighborhoods can be defined in terms of arcs".
- Section 3.2.2, pp. 957-960: SRC (30), lm-SRC (33) with alpha <= gamma sum a_ir, arc-memory
  lam-SRCs, elementary cuts (34), strengthened capacity cuts (35), clique cuts (36), k-CEC and strong
  degree cuts (37)-(38); all are either rank-1 rounding of cover rows, clique, or elementarity cuts
  for non-elementary columns.
- Section 3.4.1, pp. 961-962: fixing by reduced cost on arc or arc-load ("CI") variables, computed
  by forward and backward labeling; "relaxed shortest paths such as ng-paths can be computed,
  yielding only lower bounds on the arc reduced costs".
- Section 3.4.2, p. 963: enumeration of routes with rc < gap, hybrid with branching; Contardo and
  Martinelli price by inspection on pools of up to 5 million and separate "more nonrobust cuts
  without dramatically impacting the complexity of the pricing algorithm".
- Section 3.5, pp. 963-964: dual stabilisation (Wentges smoothing, interior points).

Mapping. Confirms that every VRP gain listed comes from (i) pricing relaxations we do not need,
(ii) rank-1 / clique cuts we measured, (iii) fixing plus enumeration, (iv) branching on aggregate
counts first. Dual smoothing (3.5) is the cheap fix if E1/E3's DW ascent tails off. Nothing beyond
records 1-8.

### 10. Ryner, Kronqvist and Karlsson, "A cutting plane algorithm for globally solving low dimensional k-means clustering problems", arXiv 2402.13595v1 (.tex)

Read: whole .tex.

- Proposition 1 (section 2.1): k-means equals min over the relaxed assignment polytope of
  c_0 - sum_j ||X Gamma e_j||^2 / (1' Gamma e_j), because the objective is concave in the aggregate
  Z = (X Gamma; 1' Gamma) (joint convexity of ||a||^2/b), so a vertex is optimal.
- Algorithm 1 and Theorem 1 (section 3): outer-approximate the (d+1)k-dimensional image of the
  polytope by cutting planes from linearisations; convergence to the global optimum.
- Section 4: symmetry breaking, integer cluster sizes, bounding box.

Conditions. Concave objective in a (d+1)k-dimensional aggregate; "computationally feasible for small
k ... and d".

Mapping. Fails both conditions. Our cost for a fixed split is ||s_a/p - s_b/q||^2 in the half sums,
convex, not concave, and the design cost is a difference of two concave clustering terms (Part 1
identity of the earlier digest), so relaxing assignments to the hull loses exactness (that loss is
the column LP's gap). The aggregate dimension is (T+1) x (number of groups), with T ~ 40 noise
dimensions and n/4 groups. Not applicable.

### 11. Contardo and Martinelli, "A new exact algorithm for the multi-depot vehicle routing problem under capacity and route length constraints", Discrete Optim. 12 (2014) 129-146

Read: sections 1-5 in full; 6 skimmed.

- Strong degree constraints (15), section 3.2, p. 133; k-CEC (16) and Theorem 3.1, p. 133 (routes
  revisiting j within k nodes are non-basic): elementarity cuts, irrelevant for elementary columns.
- Section 4.3, pp. 137-138: DSSR combined with underestimation of non-robust cut duals (subtract
  sigma/2 from edge costs and drop the resource) so the relaxed pricing is still a lower bound;
  ng-sets and cut resources enlarged from the 20 most negative columns of each iteration
  (Algorithm 2, p. 139).
- Theorem 4.1, eq. (41), p. 138: completion bounds for iteration k are built from the labels of
  iteration k-1, with correction terms u_1..u_6 for cut duals counted twice or half; labels with
  lb(L) >= 0 are fathomed.
- Section 5, pp. 138-140: three stages: compact LP plus cuts and edge fixing; SP column-and-cut
  generation with escalating non-robust cut budgets and fixing before each round ("70% ... column
  generation, 20% in variable fixing and 10% in column enumeration"); enumeration of all columns
  with rc <= z_ub - z_lb (5 million / 13 GB limits), then unlimited cuts on the pool, then MIP.

Mapping. Theorem 4.1's mechanism is the one E2 needs: in an iterated relaxation, the coarser
iteration's DP values are valid completion bounds for the finer one, so states that cannot complete
below UB are dropped and the finer DP touches only states within the gap. Valid for a bound used to
prune (the result is min(bound, UB), which is what the tree consumes). The staged escalation with
fixing between rounds is the "stronger bound in the tree" recipe. Dominated: the cuts yes; the
completion-bound mechanism no.

---

## Part 2. Skimmed application papers (bounding or fixing technique beyond the core set)

- Robust VRP with drones, Transp. Res. B 174 (2023) 102781: SRCs, standard BPC accelerations.
  Nothing new.
- Equity-aware dial-a-ride, Transp. Res. B 192 (2025) 103149 (both folders): trip-based labeling,
  ng and DSSR in pricing. Nothing new.
- Robust VRPTW, Comput. Oper. Res. 40 (2013) 856-866: robust resource and path inequalities for
  uncertain travel times. Nothing new.
- Robust VRPTW, Transp. Sci. 53(4) (2019) 1043-1066: robust labeling, SRCs. Nothing new.
- EVRP with recharging via logic-based Benders inside BCP, Comput. Oper. Res. 145 (2022) 105870:
  combinatorial Benders cuts lifted to "multi-tournament" inequalities on infeasible partial routes
  (section 3.9). Our groups are all feasible, so there is no infeasible-path structure to cut.
  Nothing new.
- Unified exact approach for VRP variants, Comput. Oper. Res. 162 (2024) 106467: section 5.4,
  dynamic ng-memory augmentation from cycles of the fractional solution (Roberti-Mingozzi 2014,
  Bulhoes et al. 2018): the DSSR growth rule again. Nothing new.
- Gate assignment by column generation, Expert Syst. Appl. 238 (2024) 121792: SRCs on a set
  partitioning master. Nothing new.
- Location-routing with heterogeneous fleet, Transp. Res. E 193 (2025) 103862 (both folders):
  branching order depots, then vehicle counts, then counts by vehicle type, then strong branching on
  cutsets (section 4.1); route enumeration and fixing (4.3-4.4). The type-count branching level is
  the shape-count analogue cited in record 8; otherwise nothing new.
- Time-dependent green VRPTW BCP (Bologna author copy, JOC): SRCs, time-dependent labeling. Nothing
  new.
- Ropke and Cordeau, BCP for the PDPTW (Transp. Sci., DTU copy): shows several earlier PDPTW
  inequalities are implied by the set-partitioning LP, and the elementary column set implies more;
  the same pattern as the 2-partition result in record 6. Nothing new.
- E-VRP with heterogeneous recharging, Nafstad et al. 2025 (INFORMS): DSSR and fixing in pricing.
  Nothing new.
- Two-echelon drones BCP, Comput. Oper. Res. 173 (2025) 106869; time-dependent truck-drone BPC,
  Comput. Oper. Res. 182 (2025) 107104; periodic VRP with intermediate facilities, EJOR 331 (2026)
  601-614: standard BCP components. Nothing new.
- Not in the brief's list but relevant to the certificate bar: Neumaier and Shcherbina, Math.
  Program. 99 (2004) 283-296, section 3, eq. (5), pp. 286-287: a rigorous LP lower bound from an
  approximate dual y and variable bounds, mu = y'b - xbar' (A'y - c)_+ under directed rounding. The
  same recipe certifies E1's Lagrangian value: run the min-plus DP with costs rounded down
  (cost_lo, round-down additions) and the penalty constant summed with round-down.

---

## Part 3. The specific questions

### ng-route / DSSR / SSR with exactness enforced locally on all markets

The usable form is a state-space relaxation of the exact lowest-first sweep, not of a route.

Order the markets 1..n. Open each group at its first market. State at position i: the set M of
markets ahead of i that are known to be covered. A hard set H (always tracked when covered) and a
window W_i = (i, i + w] (tracked if covered by a group opened at most w positions back); markets
outside H whose coverage may be forgotten are soft (row dualized with multiplier lambda_j).
Transitions at i:
- i in M: pass (no group may open at i).
- i not in M, i hard: open exactly one group G with first market i, G \ {i} disjoint from M.
- i not in M, i soft: open at most one such group, or pass.
- M' = (M union G \ {i}) intersect (H union W_i), minus i.
Objective: sum over opened groups of (c_G - lambda(G intersect soft)) plus sum of soft lambda; the k
row by a group counter in the state or by sigma.

Validity. Every exact cover is a feasible path: tracked markets are covered, so disjointness from M
holds; a hard market not in M was not covered earlier (it would have been tracked), so a group
opens at it; a soft market covered by a forgotten group passes; at most one group has i as its
first market. Hence the DP minimum plus the penalty constant is a lower bound for every lambda.

Relation to what is measured. Ordering S first, H = S, w = 0 reproduces the cluster DP's feasible
set, minus outside solutions that open two groups at the same first market. So at equal multipliers
this bound is at least the cluster bound. With H empty and w = 0 its Lagrangian dual is L (the kept
set "at most one opening per market" has the integrality property and is implied by the cover rows),
so all strength comes from tracked conflicts and hard rows.

When a row can be hard ("exactness on all markets"): market j is hard-safe iff for every survivor
group containing j and opening before j, j is tracked at that opening (j in H, or within w of the
group's first market). With H = all markets the bound is the exact optimum over survivors, and the
DP is then exponential in the hypergraph's vertex separation number, which for the noise groups
(cheap quadruples of far-apart markets) is probably near n/2.

DP state size for groups of at most 2Q markets: a state is a subset of the tracked frontier
F_i = (H union W_i) intersect (i, n], at most 2^|F_i| at position i and in practice the number of
reachable footprints of disjoint partial covers; an opening adds at most 2Q - 1 members; transitions
per state = survivors opening at i (at a median of 75-146 survivors per market, about 40 per
position at Q = 2, n = 60). Work ~ sum_i (reachable states at i) x (openings at i), times the group
counter range if kept. The cluster DP's 2^20 cap becomes a cap of about 20 on the tracked frontier
at any position, with no cap on |H|. ng neighbourhoods map to the per-opening tracking choice
(track member j if j is in N of the opening market); rows stay soft unless the hard-safe test holds.
DSSR (Righini-Salani section 7) is the rule for growing H: add the soft markets covered 0 or 2+
times in the relaxed optimum, re-order to keep the frontier small, re-solve.

### Limited-memory subset-row cuts

lm-SRCs (Pecin et al. eq. (14), Algorithm 1, p. 69) keep labeling tractable by resetting the cut's
counter when a route leaves the memory set; with enumerated, unordered group columns the counter
never resets and the cut equals its SRC (eq. (13), p. 68). We price by inspection, the regime in
which Pecin et al. (section 4.3, p. 77) and Contardo-Martinelli lift all lm-SRCs to SRCs. So
limited memory buys nothing here, and what full SRCs add is the measured rank-1 closure (2-9% at
Q = 2). No source in this set gives a cut outside the rank-1 closure of the cover rows other than
cliques (measured, 14%) and elementarity cuts (vacuous for elementary columns).

### Vanderbeck's aggregate-count branching versus our shape disjunction

Same object. The shape disjunction branches on class counts for a partition of the columns by an
attribute (Vanderbeck 2000, section 2, pp. 117-118). At the root, kept counts and dualized counts
give the same Lagrangian dual (integrality property of the count system); Vanderbeck 2011
Proposition 8 (p. 279) gives the bound at any pi in closed form, sum pi + sum_s n_s min_{G in s}
rc_G(pi), which is the per-node evaluation the tree needs. Carrying it into tree nodes: branch on g
first and on the shape vector second, keep the count rows in all descendants, and fix by reduced
cost against each subtree's own bound and duals. Arms with an integral LP shape vector gain nothing
at this level.

### Path-reduced-cost fixing versus our per-group fixing

Irnich et al.'s Theorem 1 (p. 303) eliminates a compact variable when every column using it has
reduced cost above the gap. With every group enumerated, per-group fixing is already at least as
strong on every compact variable. The transfers that are not dominated: (a) forward/backward DP
values of the strong bound give each group the strongest bound with x_G = 1 at the current
multipliers (Proposition 5's form), so fixing can use the cluster or sweep bound in place of L;
(b) Proposition 4's lesson: maximise each group's fixing bound over a pool of duals.

---

## Part 4. Ranked experiments

E1. Sweep-DSSR bound (generalises the cluster bound past 20 markets). Build the sweep of Part 3 with
H grown by DSSR from the round-1 dense S, tracked frontier capped at 16-20, DW multipliers on the
soft rows as in `cand_dw.py`.
- Cheapest first measurement (seconds, no DP): on each 60-market and 40-market arm, compute the
  vertex separation profile (max tracked frontier along a greedy min-frontier order) of (i) the LP
  support groups, (ii) survivors with rc <= tau for tau = 10%, 25%, 50% of UB - L, (iii) all
  survivors. If (i)-(ii) have frontier <= 20 with H covering most markets, the bound can hold most
  rows hard; if the frontier exceeds 20 once H passes about 20 markets, E1 reduces to the cluster
  bound.
- Then: candidate file through `bound_search.py score`; compare per arm with `cand_dw.py`; validity
  on the 200 small panels (by construction >= cluster at equal multipliers, so any arm where it
  scores below cand_dw signals a DW-convergence or ordering bug).
- Prediction: on the 60-market arms, between the cluster bound's 3% and its 40-market value (14-24%),
  decided by the frontier diagnostic; the cancelling far-apart quadruples are what keeps the frontier
  wide, so the low end is more likely on the rw arms. On arms of at most 20 markets equal to the
  cluster bound.

E2. Completion-bounded DP (Contardo-Martinelli Theorem 4.1 mechanism; Righini-Salani section 4.3
half-way search). Use the coarse relaxation's backward values (cluster at |S| = 16, or E1 at a small
frontier) as completion bounds and prune states of the finer DP whose forward value plus completion
exceeds UB; report min(bound, UB). Needs a heuristic UB inside the candidate (it may not read
opt_up); a local search design cost is enough.
- Cheapest measurement: on the 60-market arms, count surviving states of the exact cluster DP at
  |S| = 20, 24, 28 with and without pruning, and the seconds per DW iteration.
- Prediction: the surviving state count drops by orders of magnitude when UB - L is small relative to
  typical trace costs, letting |S| (or E1's frontier) reach 24-28 in the same time; closure follows
  round 1's |S|/n curve (9% at 16/60 dense, 3% at 20/60), so roughly +2 to +5 points on the
  60-market arms. This is the cheapest path past the 2 point bar on those arms if E1's frontier
  diagnostic is unfavourable.

E3. Combined bound by redundant state (Christofides p. 148; Vanderbeck 2011 Proposition 8). Add the
group counter g (and, on Q >= 3 and GeoLift arms, the shape counts) as a kept resource inside the
cluster DP, with the outside groups chosen by a knapsack over g, and take the least value over the
admissible g (or shape vector) leaves.
- Cheapest measurement: extend `cand_dw.py`'s DP state with g (state x n/2), rescore all 13 arms.
- Prediction: at least max(shape, cluster) on every arm; on GeoLift (shape 61-75%, cluster 18-28%)
  above the shape value by a few points; on seasonal Q = 2 equal to the cluster bound (integral
  shape vector).

E4. Fixing with the strong bound (Irnich Proposition 5 / Theorem 1 transfer, Pecin section 4.2,
Vanderbeck subtree counts). At the root: (a) survivors under L + rc_G; (b) under max over a dual
pool; (c) under the cluster DP's forward/backward lb_G; (d) per shape-leaf subtree under L_leaf.
- Cheapest measurement: survivor counts only, no tree, on all 13 arms; then proof nodes on one
  GeoLift and one 40-market seasonal arm with (c) and (d) wired into the DFS.
- Prediction: (b) removes a few percent of survivors; (c) removes survivors roughly in proportion to
  the cluster bound's closure on that arm; (d) on GeoLift removes most survivors in the subtrees that
  remain. The node counts should move by the roadmap's 12-14x per point of gap closed only for (c)
  and (d).

E5 (negative check, cheap). Weighted q-path SSR (Christofides (B)-(C), p. 150) with random and with
Fiedler-ordered integer weights as a 0/1 knapsack over survivors with Lagrangian penalties.
Prediction: < 0.5% on seasonal arms. One run closes the SSR-by-weights branch with a number.

---

## Part 5. Claims not checked at the source

- Christofides et al. 1981: every displayed recursion and bound ((2)-(17), (25)-(33)) is an image
  that `pdftotext` did not extract; the content above is from the prose. Formulation 1 (25a) and
  the VI.A/VI.B text were legible.
- Righini-Salani: page numbers inferred from page markers in the extracted text; Boland et al.'s
  "Space Augmenting Algorithm" (cited p. 156) not checked.
- Baldacci et al. 2011 Theorem 1: proof is in the e-companion, not available.
- Grotschel-Wakabayashi Theorem 3.2 is their summary of the 1987 paper; facet proofs not checked;
  2-chorded cycle and wheel left-hand sides not extracted. The implication of the 2-partition
  inequalities by the column LP is my derivation, checked numerically on one size (n = 9, Q = 2) only;
  2-chorded cycle and wheel inequalities not checked against the column LP.
- Vanderbeck 2011 sections 3-6 (the nested scheme, Definitions 1-7, Propositions 1-6) were skimmed,
  not checked line by line; Proposition 8's use of marginal bounds was checked against Definition 8.
- Costa et al.: page numbers from running headers; the cited works inside (Pecin et al. 2017a,
  Contardo-Martinelli, Spoorendonk-Desaulniers, Bulhoes et al.) not opened except Contardo-Martinelli
  (record 11) and Pecin et al. 2017b (record 4).
- Ryner et al.: .tex not compiled; theorem numbers by order in the source.
- The sweep relaxation in Part 3, its dominance over the cluster bound, the hard-safe condition and
  the lb_G forward/backward formula are my constructions from the sources, not results stated in
  them; none has been implemented or tested.
- Whether round 1's `cand_dw.py` treats groups that cross S exactly as the sweep with H = S, w = 0
  does (needed for the dominance claim) was not checked against its code.
