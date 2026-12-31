# Sources: the QP front door

Page numbers are the printed ones, read in the editions given.

## boyd2004
- Boyd and Vandenberghe, Convex Optimization, Cambridge University Press, 2004.
- A convex function lies above its tangent: (3.2), p. 69. Used in `kernels.bound`.
- A dual feasible point bounds the distance to the optimum, and gives a stopping
  rule: section 5.5.1, pp. 241-242. Used for `bound`, `gap` and `status`. The gap
  in `kernels.bound` is derived here from (3.2) and the vertices of the simplex.
- Multipliers are the sensitivities of the optimal value, when it is
  differentiable and strong duality holds: (5.58), pp. 251-252. Used for `prices`;
  a test compares them with refits that force a donor in.

## nocedal2006
- Nocedal and Wright, Numerical Optimization, 2nd ed., Springer, 2006.
- The optimality conditions are sufficient for a convex QP: Theorem 16.4, p. 464.
- The active-set method: section 16.5, Algorithm 16.3, p. 472.
- One constraint a step puts a lower bound on the iterations: pp. 476-477. Used
  for `fewest_possible`.
- Active-set methods gain from a warm start: p. 485.

## bjorck1996
- Bjorck, Numerical Methods for Least Squares Problems, SIAM, 1996.
- The active-set method for constrained least squares, on a null-space basis:
  section 5.2.3, pp. 198-200. The library's active set works this way.
- Uniqueness, p. 200: "If A is rank deficient there will still be a unique solution
  if all active constraints at the solution have nonzero Lagrange multipliers."
  Checked and not used as written: with no active constraint the condition holds
  vacuously, and a rank-deficient A then has many solutions. `kernels.judge` also
  asks that the columns at zero price have no flat direction, and proves it there.

## lawson1995
- Lawson and Hanson, Solving Least Squares Problems, SIAM Classics 15, 1995.
- Subroutine NNLS returns the solution, the residual norm, the dual vector, the
  index sets and a status flag: Appendix C, pp. 269-270. The record keeps all five.
- Nonnegative least squares, Algorithm (23.10), p. 161.
