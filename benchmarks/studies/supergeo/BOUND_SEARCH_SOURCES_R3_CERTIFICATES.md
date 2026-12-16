# Digest B: certificates and safe bounds for PANGEO's exact-design lower bound

Track: certificates and safe bounds in exact or directed-rounding arithmetic.
Read against `BOUND_SEARCH.md`, `columns.lagrangian_bound` / `_rc_lower_numpy`
(wt-bound checkout), the round-1 candidates (`shape/shape_disjunction2.py`,
`dw/`), and the VIPR repository at `ext_vipr/src` (scipopt/vipr, commit
35f6fbf6). Every PDF was read with pdftotext; page numbers are the printed page
of the version listed. Nothing here was run inside the paper or VIPR
directories. One timing (section 5) was run on synthetic data in a throwaway
`python -I -c` process.

## 0. The object being certified

For duals `pi` (free, one per market), `sigma >= 0` (row `sum x >= k`), and
rigorous per-group lower bounds `clo_G <= c_G`:

    L(pi, sigma) = sum_i pi_i + k sigma + sum_G min(0, rc_G),
    rc_G = clo_G - sum_{i in G} pi_i - sigma.

`columns.py` (module docstring, "Bound") proves `c'x >= L` for every design and
any duals, by `0 <= x_G <= 1`. The current evaluation: `rc` from `cost_lo`
in round-to-nearest with `2 gamma_{w+3} (mag + |rc|)` subtracted per group;
the negative sum with `gamma_N sum|neg|` subtracted; `sum pi` by `math.fsum`
less `|s1| u`; the total formed in `Fraction` and rounded down.

A reframing used throughout: the certified statement is a lower bound on the
optimum of the rational instance whose costs are `clo` (dyadic rationals,
exactly the doubles). Since `clo <= c` componentwise, `OPT(c) >= OPT(clo)`.
The exact checker proves `OPT(clo) >= B`; that `clo <= c` is the scorer's
lemma (Rump bounds, proved in `columns.py` and tested), which no
exact-arithmetic checker can verify cheaply (section 5.3). Neumaier's survey
names this split: rigorous relaxations of the exact problem built when the
data are formed (glopt03, Section 20, "Rounding in the problem definition",
p. 63).

## 1. Per-source findings

### Neumaier and Shcherbina, "Safe bounds in linear and mixed-integer linear programming", Math. Program. 99 (2004) 283-296

- Section 3, eqs. (2)-(5), pp. 286-287. LP `min c'x, Ax = b, x >= 0` with
  rigorous upper bounds `x <= xbar`. For any approximate dual `y` and a
  rigorous `r >= A'y - c`: `c'x >= y'b - r_+' xbar`. Code (5): round up
  `r = A'y - c` and `delta = xbar' r_+`, round down `mu = y'b - delta`.
- General form, eqs. (6)-(11), pp. 287-288. Two-sided rows `b_lo <= Ax <= b_hi`
  (equalities included), `x` in a box, `lambda ~ z - y` free, interval
  `r = A'lambda - c`: `mu = inf(lambda' b - r' x)` (10), or the directed
  rounding form (11), `c'x >= lambda_+' b_lo - lambda_-' b_hi - |r|' |x|`.
- Conditions: finite, reasonably sized bounds on all variables (p. 288, first
  remark). Applied to the raw LP, not to a non-rigorous presolve (p. 289,
  second remark). The LP solver need not be rigorous (p. 284).
- What it gives us. Our `L` is exactly (5) with `xbar = 1`: `r = -rc`,
  `r_+ = max(0, -rc)`, so `y'b - r_+' 1 = sum pi + k sigma + sum min(0, rc)`.
  The bounds `0 <= x_G <= 1` hold for every LP point, since `x >= 0` and each
  group covers a market whose row is an equality with right-hand side 1, so
  the bound holds for the LP and a fortiori for designs. NS has `sigma`
  through the inequality row's sign (`lambda` split into positive and negative
  parts in (11)); `columns.py` clips `sigma` at 0, which is the same thing for
  a `>=` row.
- Rump-gamma versus directed rounding. Equivalent in kind, and in exact
  arithmetic the identical number. As evaluated, ours is never stronger and is
  weaker by at most the a-priori slack: `e2 = gamma_N sum|neg|` plus
  `2 gamma_{w+3}(mag + |rc|)` on each group whose rc is within that slack of
  0. With `N = 4.6e6`, `gamma_N ~ 5.1e-10`; `gamma_9 ~ 1e-15`. Directed
  rounding pays only the rounding that occurs. Exact integer evaluation
  (section 5) pays nothing. In every case the difference sits near 1e-9
  relative, seven orders below a point of gap. Rounding treatment does not
  decide bound strength; it decides only whether a certificate exists. NS
  allow "a variety of other ways of doing the estimates" (p. 288), and the
  a-priori gamma bound, which numpy needs because it cannot set rounding
  modes, is one of them.
- Section 4, eqs. (12)-(14), p. 289: an infeasibility certificate, the same
  postprocessing applied to a Farkas ray. Sections 6-8, pp. 291-295: safe MIR
  and Gomory cuts through rounding Lemma 6.1 (p. 291). Not needed for a
  Lagrangian bound.

### Cook, Koch, Steffy, Wolter, "An exact rational MIP solver", IPCO 2011, LNCS 6655, pp. 104-116 (file 978-3-642-20807-2_9)

- Section 3.3, "Primal-Bound-Shift", p. 109. For `max c'x, Ax <= b,
  0 <= x <= u`: from an approximate dual `y~`, set `y^ = max(0, y~)` and
  `z^ = max(0, (c - A'y^))`, and use the bound `b'y^ + u'z^`. Computed in
  floating point with directed rounding when the data are FP-representable.
  Credited to Concorde and NS. This is our `L` in maximisation form.
- Section 3.4, "Project-and-shift", p. 110: needed only without primal bounds.
  We have the bounds, so it does not apply.
- Table 1, p. 112, root node, 57 instances: BoundShift equals the exact LP
  bound on 13, is within 1e-9 relative on 26, within 1e-3 on 2, and is
  infinite on 16 (missing variable bounds). Its mean bounding time is 1.0 s,
  the least of the four methods. With every bound finite, as ours are, the
  method loses nothing measurable against an exact LP.
- Section 2, p. 106: safe-FP is correct only for FP-representable data, so
  non-representable data need an FP relaxation. That is our `clo`.

### Eifler and Gleixner, "A computational status update for exact rational MIP", Math. Program. 197 (2023) 793-812

- Section 4.6, "Producing and verifying certificates", pp. 807-808. VIPR
  logging works with bound-shift. Bound-shift "by default only provides a safe
  objective value. The dual multipliers needed for the certificate must be
  computed in a postprocessing step" (p. 808).
- Table 9, p. 808: certificate overhead 92.5% (fpeasy), 32.8% (numdiff) and
  65.8% (miplib) of solve time, check time 9.7, 4.0 and 75.4 s. Presolve must
  be off, since PaPILO does not log (p. 807).
- What it gives us: the multipliers, not the bound value, are the certificate.
  Our root already holds `pi, sigma`, so the certificate costs nothing to emit.

### Eifler and Gleixner, "Safe and verified Gomory mixed integer cuts in a rational MIP framework", arXiv:2303.12365v3 (Nov 2023)

- Definition 1, p. 6: directed rounding of rationals to F, and recursive
  rounded sums, whose order matters.
- Lemma 1, p. 7: relax a non-FP-representable row to an FP-representable one
  using variable bounds. This is the same move as our `clo`.
- Section 3, pp. 15-16: overview of the VIPR language (aggregation by
  multipliers and line indices, assumptions, unsplit).
- Definition 2, p. 18, weak domination. `a'x <= b` weakly dominates
  `a''x <= b'` with respect to `l <= x <= u` if there are `delta+, delta- >= 0`
  with `a + delta+ - delta- = a'` and
  `b + sum delta+_i u_i - sum delta-_i l_i <= b'`. Completion appends the
  differences as multipliers on the bound rows. This is precisely the
  Lagrangian correction: with `a` the aggregated cover and k rows and `a'` the
  objective, `delta` is the vector of reduced costs, and the `x_G <= 1` rows
  absorb the negative ones. The checking software gained a completion script,
  `viprcomp` (p. 18).

### Cheung, Gleixner, Steffy, "Verifying integer programming results", IPCO 2017, LNCS 10328, pp. 148-160 (file 978-3-319-59250-3_13 (1))

- Section 2, p. 151: linear inequality inference. `c'x >= v` is inferred if
  `c' = d'A + ...` and `v = d'b + ...` with sign-correct multipliers
  (Remark 1: a dual feasible solution).
- Section 3, p. 152: Chvatal-Gomory rounding.
- Section 4, pp. 152-154: branch-and-cut certificates "flattened" into a list.
  Branching is on split disjunctions `a'x <= delta` or `a'x >= delta + 1`
  (integral `a'x`). Assumptions are discharged by "unsplitting" (Fig. 1,
  p. 154). "As any linear inequality can be introduced as an assumption,
  branching can be performed on general disjunctions" (p. 154).
- Section 5, pp. 154-157: `viprchk` uses GMP exact rationals. Table 1, p. 156:
  certificate sizes up to about 10 GB raw (77 MB average on easy-solved
  instances). Checking is much faster than solving.

### VIPR repository (scipopt/vipr 35f6fbf6): spec v1.1, viprchk.cpp, viprcomp.cpp, examples

Spec v1.1 against v1.0. The diff is typographic, plus two additions under
"Reason format": `{ sol }` cutoff bounds and "New in version 1.1: incomplete
keywords":

- `{ lin weak { n t_1 j_1 nu_1 v_1 ... } p i_1 lambda_1 ... }`: the combination
  only weakly dominates. The inner braces list local bounds (U/L, variable,
  certificate line, value), or `{ 0 }` to use global bounds.
- `{ lin incomplete i_1 ... i_n }`: active constraints only. `viprcomp` solves
  an exact LP (SoPlex, rational mode) to find the multipliers.
- Rules otherwise ("Reason format"): `asm`, `lin`, `rnd`, `uns` (two
  assumptions `a'x <= beta`, `a'x >= beta + 1`, with integer `a`, integer
  `beta` and integer variables), `sol`. Domination ("Domination of
  constraints") is strict: `a = a'` coefficient for coefficient.
  "Suitable linear combinations" requires every `lambda_j s(C_j)` of one sign
  (equalities free). "Bound constraints ... are not treated specially"
  ("Constraints"). They must be listed first in the CON section
  ("CON section").
- "Numbers": values are finite decimals or fractions, so every double, and
  every `C / 2^E`, is written exactly.

viprchk.cpp. All values are `mpq_class` (GMP). A constraint is a
`map<int, mpq_class>`. `readLinComb` accumulates
`coefficients[idx] += a * coef` over every referenced constraint's map, and
`rhs += a * rhs_j`. Per `lin` line, the cost is the total number of nonzeros
of the referenced constraints in GMP map operations, then a coefficient-wise
domination check against the claimed row. viprchk has no `weak` or
`incomplete` handling (grep). Those lines must go through viprcomp first, as
the example comments say ("needs to be completed prior to verification").
`viprchk_parallel.cpp` (TBB) exists.

viprcomp.cpp, `completeWeakDomination`. For each variable in the aggregated
row, `boundmult = target_coef - derived_coef`. For a `G` row it uses the lower
bound when `boundmult >= 0` and the upper bound when it is negative, from the
local list or from `getGlobalBound`. Global bounds come from the CON section's
bound constraints, plus DER bound changes marked `global` (release notes 1.2).
It appends `boundmult / boundfactor` to that bound row's multiplier and adds
`boundmult * boundval` to the right-hand side. It refuses equality targets
("cannot complete weak dominated equality constraints") and aborts with an
error when a needed bound is absent. `--soplex=off` skips SoPlex when only
`weak` lines occur.

Examples. `cg.vipr`: a pure CG proof (lin, rnd). `paper_eg3_weak.vipr`:
`C8 G 1 0 { lin weak { 0 } 3 1 -1/3 2 -1 10 14/3 }`, completed from global
bounds. `paper_eg3_incomplete.vipr`: `{ lin incomplete 10 }`.

What a VIPR file for our root bound looks like (n = 40 markets, Q = 3,
N = 4,598,438 groups, 26,717,080 member nonzeros; the counts are the
binomial sums for sizes 2 to 6):

```
VER 1.1
VAR 4598438
g0 g1 ... g4598437
INT 4598438            % needed only if later lines branch (uns); empty for the root LP bound
0 1 ... 4598437
OBJ min
4598438  0 c_0  1 c_1 ...            % c_G = clo_G exactly (dyadic, as a fraction or decimal)
CON 9196919 9196876                  % 2N bound rows, then 40 cover rows + 1 K row
lo0 G 0 1 0 1   up0 L 1 1 0 1  ...   % x_G >= 0, x_G <= 1 for every G
cov0 E 1 <deg_0> g 1 ...             % one equality per market, 26.7M nonzeros in all
...
K G k 4598438 0 1 1 1 ...            % sum x >= k
RTP range B inf
SOL 0
DER 1
root G B OBJ { lin weak { 0 } 41  cov0 pi_0 ... cov39 pi_39  K sigma } -1
```

- viprcomp can complete it from the duals alone. With `{ 0 }`, the
  completion takes `x_G >= 0` where `rc_G >= 0` (contributing 0) and
  `x_G <= 1` where `rc_G < 0` (contributing `rc_G` to the right-hand side),
  and the completed right-hand side is exactly `L(pi, sigma)`. The claim
  `B <= L` is then a domination check. `sigma >= 0` satisfies the sign rule
  for the `G` row; the cover rows are equalities and take either sign. The
  target `OBJ >= B` is a `G` row, so the refusal for equality targets does not
  apply.
- Size, estimated from the format and not written out. VAR about 40 MB, INT
  about 35 MB, OBJ about 130-220 MB (19-digit numerators, 2^E denominators),
  bound rows about 200 MB, cover rows about 240 MB, K row about 40 MB. The DER
  line is under 2 KB before completion and adds about 200 MB after (4.6M bound
  multipliers). About 0.9 GB raw in all.
- Check cost, estimated and not measured. About 55M `map<int, mpq_class>`
  entries live at once (rows, objective, accumulator), at about 100-120 B
  each, plus 9.2M `Constraint` objects: about 6-8 GB RAM. About 40M GMP
  multiply-adds and inserts for the one line, plus parsing 1 GB of rationals:
  of order one to a few minutes. The proved fact is only "this one dual vector
  gives B". The problem statement dominates the file, and it is the
  enumerated pool of groups.
- The shape disjunction maps onto `asm` and `uns`, at a cost (section 2b).

### Applegate, Cook, Dash, Espinoza, "Exact solutions to linear programming problems", Oper. Res. Lett. 35 (2007) 693-699

- Table 2, p. 695, pilot4: double 0.20 s, GMP-float 64 bits 5.57 s, 128 bits
  5.82 s, 1024 bits 30.59 s, GMP-rational 5547.03 s. Rational arithmetic in an
  inner loop costs about 2.8e4 times double.
- Algorithm 1, p. 695 (QSopt_ex): solve in floating point, test the basis in
  rationals, raise precision only on failure. Rational reconstruction of
  primal and dual by continued fractions.
- What it gives us: keep rationals out of the per-group loop. An exact check
  over 4.6M groups has to use fixed-width integers (section 5).

### Gleixner, Steffy, Wolter, "Iterative refinement for linear programming", ZIB Report 15-15 (2015) (file 4948)

- Theorem 3.1, p. 4: for `min c'x, Ax = b, x >= l` and any `x*, y*` and
  scalings `Delta_P, Delta_D`, the LP with `c^ = c - A'y*`, `b^ = b - Ax*`,
  `l^ = l - x*` maps solutions and tolerances one to one (each tolerance
  divided by the scaling).
- What it gives us: a way to the exact LP value, if one were wanted. The
  Lagrangian bound is valid at any duals, so it is not needed for L. It would
  matter only if a certificate had to show that `L` equals the LP value.

### Baldacci, Coniglio, Cordeau, Furini, "A numerically-exact algorithm for the bin packing problem", INFORMS J. Comput. preprint (Aug 2022 history line; file dated 2023)

The closest setting: a set-covering column LP (plus SR3 cuts), branch-price-
and-cut, and pattern enumeration by reduced cost.

- Section 3.1, pp. 8-11. Scaled integer duals `pi_int = floor(K pi_float)`,
  `rho_int = floor(K rho_float)`, diminished duals `pi_int / K`. All pricing
  runs on `c_S(pi_int, rho_int, K) = K - sum pi_int - sum rho_int` in 64-bit
  signed integers, so "truncation errors are completely avoided and the
  pricer always produces an exact solution" (p. 9). The overflow guard is
  `K <= min(I_max / p^, I_min / q^)`, eq. (3), p. 10, checked at runtime.
  Floor keeps `pi_dim <= pi_float` for `pi >= 0`, which preserves dual
  feasibility in covering.
- Proposition 1, p. 10: two-phase column generation terminates with integer
  pricing. Proposition 2, p. 11: `z(MP) - (|N| + |T|)/K <= z_dim <= z(MP)`,
  the price of the grid.
- Section 3.2.1, Propositions 3 and 4, pp. 12-13. Farley's bound
  `z_dim / (1 - c_min)` holds for any (infeasible) diminished dual. It
  dominates the Lagrangian bound `z_dim + UB c_min` with `UB` a bound on the
  number of columns (bin packing: unit costs).
- Section 3.3, Algorithm 1, p. 15: phase I runs the float LP until a column of
  reduced cost below the solver's tolerance, `|c| < eps_0`, appears. Phase II
  switches to a rational LP (with `K > 1/eps_0`, p. 16).
- Section 4.2, pp. 18-19: exact integer pattern enumeration of every column
  with reduced cost `< UB - LB` at the final integer duals, for any "feasible
  (but not necessarily optimal)" dual. The reduced set problem is then solved
  by their own exact B&C, not a floating MILP, with the objective cut
  `UB - 1` (p. 20).
- What transfers directly:
  1. Integer-scaled duals and fixed-point reduced costs with an explicit
     overflow guard. This is the checker of section 5. For us the duals need
     no feasibility repair: the Lagrangian form is valid for any duals, so the
     prover may round `pi` to the grid in any direction. Their Prop. 2 loss
     becomes `<= (n + 1) 2^-E` plus the grid rounding of `clo` on negative-rc
     groups.
  2. Reduced-cost enumeration in exact integers against `UB - LB`. This is
     already PANGEO's survivor rule; do the comparison in the same integers.
  3. Not transferable as stated: Farley's form needs costs bounded away from 0
     and its Prop. 4 comparison uses unit costs. With free `pi` (equality
     rows) and positive `clo`, a scaled bound `b'y / theta`,
     `theta = max_G (pi(G) + sigma) / clo_G`, is still valid. This is my
     derivation, not in the paper. It fails when some `clo_G = 0` with
     `pi(G) + sigma > 0`. Neither dominates the other in general, and both
     equal the LP value at optimal duals.
  4. The two-phase switch to a rational LP is not needed for a bound. It
     would be needed only to certify the LP optimum itself.

### Chen, Mine, Cousot, "A sound floating-point polyhedra abstract domain", APLAS 2008, LNCS 5356, pp. 3-18

- Section 4.3, "Rigorous Linear Programming", eq. (5), p. 10: NS's bound
  restated for `min c'x, Ax <= b`, `mu = inf(y'b - r'x)` over a box, with the
  same rounddown/roundup code. A negative answer is "don't know", never
  unsound (p. 11). Adds nothing for us beyond NS.

### Neumaier, "Complete search in continuous global optimization and constraint satisfaction", preprint Nov 28, 2003 (Acta Numerica 2004) (file glopt03)

- Section 20, pp. 63-65. NS bounds certify LPs "with finite bounds by simple
  pre- and post-processing" (p. 64). Theorem 20.1, p. 64: `{x in xbox,
  Ax in bbox}` is empty iff some `y` has `(y'A) xbox intersect y'b = empty`.
  Eq. (100), p. 65: a multiplier certificate against a known `f_best`.
  "Certification of upper bounds" (p. 64): an objective value bounds above
  only at a feasible point.
- What it gives us: our upper bound `z` must be the `cost_up` sum of an
  exactly feasible design, which a combinatorial check gives (every market
  covered once, group sizes in range).

### Lebbah, Michel, Rueher, Daney, Merlet, "Efficient and safe global constraints for handling numerical constraint systems", SIAM J. Numer. Anal. 42 (2005) 2076-2097 (file coprin1)

- Proposition 7.1, p. 2090: a safe FP linearization with outward-rounded
  coefficients over a box. Section 7.2, p. 2091: safe simplex bounds through
  NS. Nothing beyond NS for our purposes.

### Hladik, "Interval Linear Programming and Extensions" (Springer, 2025, ISBN prefix 978-3-031-85096-7), Section 12.3.3 "Verification in Linear Programming", pp. 307-313

- Algorithm 12.1, p. 308: basis verification by verified enclosures of
  `A_B x_B = b` and `A_B' y = c_B`, then `inf(c_N' - y'A_N) >= 0`.
- Proposition 12.32, p. 309: a box containing a feasible point gives
  `f* <= sup(c' xbox)`. Jansson's upper bound (12.26).
- NS lower bound, pp. 309-310: `f_lo = y~'b - (r_+)' xbar`, evaluated safely.
  "The quality of the lower bound depends on quality of the dual optimal
  solution y~ and the upper bound xbar", and a large `xbar` is offset by a
  tiny `r_+` (p. 310). Pitfalls are attributed to Guilbeau et al. (2016,
  2017), not read (list at the end).
- Example 12.33, pp. 310-311: NS gives [1.999999999999643, 2.000000000000354]
  against Jansson's [1.999999999999975, 2.000000000000002] for a degenerate LP
  with value 2; with interior-point duals, NS's upper end moves to
  2.000015004316247 (p. 312). The bound follows the dual's accuracy.
- Notes, p. 313: exact rational LP "can be quite costly" (Gartner 1999, not
  read).
- What it gives us: confirms our L is the book-standard verified lower bound.
  With `xbar = 1` there is no big-M amplification.

### Puranik and Sahinidis, "Domain reduction techniques for global NLP and MINLP optimization", Constraints 22 (2017) 338-376, Section 6 "Reduction of suboptimal domains"

- Eqs. (22)-(23), p. 352. With relaxation value `L`, upper bound `U` and
  multiplier `lambda_j > 0` on an active bound `x_j <= x_j^u`:
  `x_j >= x_j^u - (U - L)/lambda_j` keeps every solution better than `U`
  (attributed to Ryoo and Sahinidis 1996, Theorem 2, not read). Eqs. (24)-(25),
  p. 353: probing and constraint versions.
- p. 353: "Lebbah et al. [112] provide a safe way of implementing
  duality-based reduction techniques in the context of floating point
  arithmetic. It must be noted that suboptimal Lagrangian multipliers often
  provide greater reduction" (refs [112], [185], [171] not read).
- Section 6.1, pp. 353-355: Tawarmalani-Sahinidis unified theory. Any dual
  feasible solution yields reductions; Lagrangian variable bounds (Gleixner et
  al.) aggregate relaxation rows by duals.
- For binaries this is reduced-cost fixing: `x_G = 1` forces
  `c'x >= L + max(rc_G, 0)` (columns.py), so `rc_G > U - L` fixes `x_G = 0`.

### Khajavirad and Sahinidis, "A hybrid LP/NLP paradigm for global optimization relaxations", Math. Prog. Comp. 10 (2018) 383-421

- Section 2.5, "Safe lower bounds", pp. 394-395: cuts admitted only under
  scaling conditions; LP primal-dual pairs checked for feasibility and zero
  gap; when slightly primal-infeasible but dual feasible, the dual objective
  is used by weak duality; Farkas certificates checked before pruning. No
  directed rounding is described, and the checks as written run in floating
  point. This is the weakest notion in the set and is not a certificate.

### Chindelevitch, Trigg, Regev, Berger, "An exact arithmetic toolbox ...", Nat. Commun. 5:4893 (2014) (skim)

- Methods, "Description of the MONGOOSE pipeline": all computation in
  Python's `fractions` module, LPs by QSopt_ex. "The rational dual variables
  output by the solver provide a certificate ... verified independently of the
  solver." Reported cost: under 6 min per model for essential reactions and
  synthetic-lethal pairs (Results). Python Fractions are workable at
  metabolic-model scale (thousands of reactions), not at 4.6M groups (section
  5).

## 2. VIPR: can it express our three bounds?

(a) Root bound: yes, as one `lin weak { 0 }` line with 41 multipliers, given
the full problem statement (section 1, VIPR). Completion is mechanical from
the duals alone. Cost: an approximately 0.9 GB file whose bulk is the
problem, and several GB of GMP maps in viprchk. It also certifies only
`OPT(clo) >= B`, as any checker must (section 0).

(b) Shape disjunction: yes, with `asm`/`uns`, but impractical after
completion. Each shape count `y_s = sum_{G of shape s} x_G` has integer
coefficients on integer variables, so `y_s <= c` or `y_s >= c + 1` is a legal
split ("Reason format", `uns`). Build the multiway disjunction as chains of
binary splits:

1. On `g = sum x` for `g = k .. g_last`. The `<= k - 1` side is absurd from
   the K row; each pair `<= g`, `>= g` fixes g. The last side `>= g_last + 1`
   is the tail, bounded by a `lin weak` with `sigma` on that assumption.
2. Inside each g, chains on `y_{s_1}, y_{s_2}, ...`. A leaf with exact
   `v in V_g` is a `lin weak` with `pi` on the cover rows and `lambda_s` on
   the assumption pair: a `>=` assumption takes `lambda >= 0` and a `<=`
   assumption takes `lambda <= 0`, so a free `lambda_s` uses whichever member
   of the pair matches its sign.
3. A vector off `V_g` (`sum size_s v_s != n`) is an absurdity by `lin`: the
   sum of the cover rows has coefficient `|G|` on `x_G`, which cancels
   exactly against `size_s` times the `y_s` rows. About `n + #shapes`
   multipliers.

Before completion every line is small. After completion each leaf line
carries 4.6M bound multipliers (about 200 MB). The candidate's leaves number
in the tens to hundreds at Q = 3 (6 shapes), so a completed certificate runs
to tens of GB. The shape assigned to each group (by `side_a`) is arbitrary for
validity: any partition of the groups into classes makes `y` linear in `x`.

(c) Cluster DP bound: no, not in practice. The statement
`sum_{G: trace on S nonempty} r_G x_G >= DP_S(r)` holds on designs, not on
the LP. VIPR has only `lin`, `rnd`, `asm`/`uns`. A CG derivation of the
exact-cover hull on 16-20 markets would be of high rank. A branch tree
cannot share DP states, because derived constraints carry their own
assumption sets, so it enumerates partitions of S, not the 2^s masks. An
extended formulation (flow over the mask lattice) changes the problem, and
proving that it projects onto the designs lies outside VIPR. The minimal
extension is a new reason, e.g. `{ dp S r-table }`: the checker recomputes the
min-plus DP over S's traces exactly and infers the inequality. The proof of
that rule is Bellman's recursion over exact covers of S. A checker that
implements one more rule is a custom checker anyway.

Verdict on (2): a custom checker is simpler and about two to three orders of
magnitude cheaper (section 5). VIPR's value would be independence, an
external, maintained checker. For (a) that is available at about 1 GB per
bound; for (b) it is available but in tens of GB; for (c) it is not available.
The custom checker does what VIPR's `lin weak` completion does, in integers:
the same mathematics, with the 4.6M bound multipliers implicit in
`min(0, R_G)` instead of written out.

## 3. Baldacci's exactness steps, and which transfer

See the Baldacci entry. Direct transfers: (1) integer-scaled duals with
fixed-point reduced costs and an overflow guard (their eq. (3)); (2) the grid
loss bound (their Prop. 2, which for us becomes `(n+1) 2^-E` plus the
flooring of `clo` on negative-rc groups); (3) exact integer reduced-cost
enumeration against `UB - LB`. Their main difficulty, an exact pricer over an
implicit column set (DP labels), does not arise for us: our columns are
enumerated. In its place, the checker must verify that the pool is complete:
every subset of 2 to 2Q markets is present exactly once. That check is
O(N log N) by sorting the member rows, or O(N) by combinatorial-number-system
indices. Their phase-II rational LP is unnecessary for a Lagrangian bound.

## 4. Reduced-cost fixing, rigorously

Conditions under which `rc_G > z - L` (or `>=`, if only strictly better
designs are sought; Baldacci 4.2, p. 19) excludes G safely:

1. `L` and every `rc_G` are evaluated at the same multipliers. The Lagrangian
   identity holds for any multipliers, optimal or not, including different
   multipliers at a node (Puranik-Sahinidis p. 353). The LP solver's reported
   objective is never used in place of `L`.
2. `rc_G` is a rigorous lower bound (from `clo`, with the rounding bounded or
   computed exactly), and `L` is a rigorous lower bound at those multipliers.
3. `z` is a rigorous upper bound on the exact cost of an exactly feasible
   design: feasibility checked combinatorially, cost the rounded-up sum of
   `cost_up` (Neumaier survey Section 20, p. 64).
4. The comparison is exact: integers on a common grid, or Fractions. The
   threshold is evaluated as `z_up - L_lo` without a floating subtraction.
   `columns.py` already compares the margin exactly.
5. In fixed point (Baldacci): the same integers `R_G` that the bound used,
   compared with `ceil(2^E z_up) - floor(2^E L)`, with the overflow guard
   asserted.

Everything else in floating point (survivor counts, ordering) only steers the
search and cannot break validity.

## 5. Cost of exact checking at 4.6M groups

Measured on a synthetic pool (n = 40, w = 6, N = 4.6M; one run on this
container, not single-thread pinned):

| method | time for N = 4.6M |
| --- | --- |
| Python `Fraction`, per group (from a 50k sample) | 50 s |
| Python `int` on a 2^-E grid, per group (from a 50k sample) | 8.5 s |
| numpy int64, vectorized, full pass (gather 6 member columns, exact split sum) | 0.30 s |

The library's numba float pass is 0.09 s (docstring of `_rc_lower`), so a
numba int64 kernel should land near 0.1 s (not measured).

The int64 scheme:

- The prover picks E with `(w + 1) * max(|pi|, sigma) * 2^E <= 2^58` and
  emits integers `P_i`, `S >= 0`. The bound is valid for any duals, so the
  rounding direction is free.
- The checker forms `C_G = min(floor(ldexp(clo_G, E)), 2^61)` as int64. This
  is exact: `ldexp` with E > 0 is exact short of overflow, `floor` is exact,
  an integer double below 2^63 converts exactly, and clipping downward keeps
  a lower bound. Then `R_G = C_G - S - sum P_i`, which fits in int64.
- The sum of `min(0, R)` is formed exactly as `2^32 sum(R >> 32) +
  sum(R & 0xFFFFFFFF)`, each part far below 2^63.
- The certified value is `(sum P + k S + sum min(0, R)) / 2^E`, one rational.
  The loss against the float duals is below 1e-17 relative at E near 64.

What exact checking cannot afford is `clo` itself. Exact rational split costs
are O(splits * m * T) per group, about 1e10-5e10 bignum operations over the
pool, so hours in Python. Treat `clo <= c` as the scorer's proved lemma. Audit
it by exact `Fraction` recomputation on a random sample of groups and on every
group in the final design and the survivor set. An exact integer recomputation
of every split's cost would need 128-bit arithmetic (the gap times
`|A||B|T` squared); it is possible in numba with two-word arithmetic and is
not costed here.

Recommendation: int64 fixed-point with exact split summation, numpy or numba.
Fractions only for the final scalar combination, and for spot audits.

## 6. Recommended certificate design

Certificate `PangeoBoundCert` (all integers, or exact rationals as numerator
and denominator):

- `instance`: n, Q, k, objective id, and SHA-256 of the panel `A` and of the
  `cost_lo` array (float64 bytes). The pool itself is regenerated: member
  rows are a pure function of (n, Q).
- `E`: grid exponent; all dual values are integers over `2^E`.
- `kind`: `root` | `disjunction` | `cluster`.
- `root`: `P[0..n-1]` (int), `S >= 0` (int), `B_num` (int; the claim is
  `B = B_num / 2^E`).
- `disjunction`: `g_last`, and a list of leaves. Each leaf is
  `{g, v (shape -> count) | tail, P[n], Lambda[shape] (free ints) or S (tail),
  B_leaf_num}`. The claim is `B = min_leaf B_leaf`.
- `cluster`: S (market list), `P` on markets outside S, `S_sigma`, `B_num`;
  optional DP table hash.
- `upper` (optional, for gap or fixing): the design's group indices,
  `z_up_num` (int, `ceil(2^E sum cost_up)`).

Checker algorithm:

1. Regenerate member rows for (n, Q). Verify the count is
   `sum_{m=2}^{2Q} C(n, m)` and that the rows are distinct (sort). Load
   `cost_lo`, verify its hash, finiteness and `clo >= 0`.
2. Assert the overflow guard: `max |P|, S, |Lambda| <= 2^58 / (w + 1)`, and,
   for `cluster`, the tighter `2^57 / (s * (w + 1))`.
3. `C = min(floor(ldexp(clo, E)), 2^61)` as int64.
4. `root`: `R = C - S - sum_j P[mem[:, j]]` (padding reads 0), `neg = min(R, 0)`,
   `sum` exactly by the split. Accept iff
   `sum P + k S + sum(neg) >= B_num`, a Python int comparison.
5. `disjunction`: re-enumerate `V_g` for `g = k .. g_last` with independent
   code (integer vectors over shapes with `sum v = g` and
   `sum size_s v_s = n`), and check that every vector has a leaf and the tail
   is present. For each leaf, do step 4 with `Lambda[shape(G)]` in place of S
   and with `sum Lambda_s v_s` in place of `k S`. Shape is a fixed function of
   the group (its stored split), so the checker recomputes it from `side_a` or
   from a stated rule. Accept iff `min_leaf >= B_num`.
6. `cluster`: `R_G = C_G - S_sigma - sum_{i in G \ S} P_i` (int64). Then
   `w(t) = min_{trace(G) = t} R_G`, clipped above to `2^57 / s`. Run the exact
   int64 min-plus DP over the 2^s masks, add `sum_{G within S^c} min(0, R_G)`
   by the split sum, add `sum_{i not in S} P_i + k S_sigma`, and compare.
7. `upper`: verify exact cover, sizes and `>= k` groups, recompute
   `ceil(2^E sum cost_up)` exactly, and compare with `z_up_num`.

Complexity:

- root: O(N w) int64 operations, about 0.3 s in numpy and about 0.1 s in numba
  at N = 4.6M. Memory: members plus 2-3 int64 arrays of N.
- disjunction: that times the number of leaves (tens to hundreds, so a minute
  or so in numpy), plus the enumeration of V_g, which is negligible.
- cluster: one O(N w) pass plus a DP of O(2^s * traces through the low bit),
  the same as the candidate's own DP: seconds at s = 20.
- Pool completeness: O(N log N).

Proof obligations, written once:

- (i) The Lagrangian inequality for set partitioning with `0 <= x <= 1`.
  `columns.py` already proves it, and it is NS (5) with `xbar = 1`.
- (ii) The leaf inequality and the cover of all designs by the leaves
  (`shape_disjunction2.py` docstring).
- (iii) The partial Lagrangian with the exact S-cover DP, by Bellman's
  recursion (`dw/cand_dw.py` docstring).
- (iv) Exactness of the integer pipeline: floor and clip downward, the guard,
  the split sum.
- (v) `clo <= c`, the scorer's lemma, outside the checker.

Optional, as an independent cross-check of (a) only: emit the VIPR file of
section 1 for small arms (n up to about 24) and run viprcomp
(`--soplex=off`) and viprchk. That validates the custom checker against an
external one on the cases they share.

A cheap strengthening found while reading, my derivation, not in any source:
every design satisfies `sum_G |G| x_G = n`, so the term `sum min(0, rc)` may be
replaced by the fractional-knapsack minimum of `sum rc_G x_G` over
`0 <= x <= 1`, `sum |G| x_G <= n`. That minimum has a closed form: greedy by
`rc_G / |G|` (invariant 8). It is at least `sum min(0, rc)` for any duals, and
it equals it at duals where the negative groups' sizes sum to at most n. At
converged root duals it is negligible. At leaf or node duals from a few
pricing rounds it may matter. The checker needs a sort of the negative groups,
O(N_neg log N_neg). It is untested; measure it before relying on it.

## 7. Claims not checked at the source

- Rump (2010), Theorem 2.1 and Higham's Lemma 3.1, as used in `columns.py`:
  not among these PDFs.
- Jansson (2004), SIAM J. Optim. 14, "Rigorous lower and upper bounds in
  linear programming": cited by NS, Hladik and `columns.py`; not provided.
- Guilbeau et al. (2016, 2017), the pitfalls of the NS bound cited by Hladik
  (p. 309): not read. What these pitfalls are, and whether they apply when
  every bound is 0 or 1, is open.
- Held, Cook, Sewell (2012), the safe column-generation bounds for graph
  coloring that Baldacci extends, and Fukasawa and Poirrier (2017), safe CVRP
  bounds: not read.
- Lebbah et al. [112] in Puranik-Sahinidis (2007), the safe duality-based
  reduction: not provided (coprin1 is the 2005 SIAM paper, a different work).
  Ryoo and Sahinidis (1996), Theorem 2, the origin of eqs. (22)-(23): not read.
- Farley (1990), the origin of Baldacci's Prop. 3: not read. The free-dual,
  general-cost version in section 1 is my derivation.
- The greedy closed form of the continuous knapsack (Dantzig 1957; Martello
  and Toth 1990): not in these PDFs.
- VIPR file size and viprchk time and memory at 4.6M groups: estimated from
  the format and the data structures in `viprchk.cpp`, not measured (nothing
  was built or run inside the repository).
- The numba int64 checker time (about 0.1 s): extrapolated from the library's
  float kernel, not measured. The numpy and Python timings are on synthetic
  data from one unpinned run.
- Baldacci et al. is the INFORMS J. Comput. review preprint; the published
  version's numbering may differ.
