# Conic solver (primal-dual interior point)

Solves

    min 0.5 x'Px + q'x + c0   s.t.  Ax + s = b,  s in K

with K a product of zero / nonnegative / second-order / positive
semidefinite / exponential cone blocks, in the NPZ interface of the task.

## Running

    ./run.sh --input INPUT.npz --output OUTPUT.npz

No build step is required (`build.sh` is not needed).  The dependencies are
Python 3.12 with NumPy 2.3.5 and SciPy 1.16.3, both preinstalled; no network
access and no compiled extensions are used.  `run.sh` execs a single Python
process, pins the BLAS thread counts to one and passes the arguments through.
SciPy is imported lazily, only for the large sparse instances.

## Method

Infeasible-start Mehrotra predictor-corrector interior point method.

* Every cone block is handled through a logarithmically homogeneous barrier
  `psi_d` of its **dual** cone, and the complementarity is linearised as

      ds + D dz = -r_c ,   r_c = s + mu_eff * grad psi_d(z) ,
      D = mu_cur * hess psi_d(z)

  with `mu_cur` the current block complementarity.  For the nonnegative cone
  this reduces exactly to the classical LP direction
  `z_i ds_i + s_i dz_i = mu_eff - s_i z_i`, so the code is a faithful
  primal-dual method for LPs and QPs.
* Cones:
  * `zero`: s is fixed to 0, the dual is free; those rows are kept as explicit
    equality rows of the reduced KKT system.
  * `nonnegative`: `psi_d = -sum log z_i`.
  * `soc`: `psi_d = -log(z'Jz)`; `D = P(v)` with
    `v = sqrt(2 mu_cur)/(z'Jz) * Jz`, i.e. `D = 2vv' - (v'Jv)J`, so the block
    is a rank-one update of a diagonal and has a closed-form inverse.
  * `psd`: the full Nesterov-Todd scaling.  With `S = smat(s)`,
    `Z = smat(z)` and `M = S^{1/2} Z S^{1/2}`, the scaling point is
    `w = S^{-1/2} M^{1/2} S^{-1/2}`; `D^{-1}` is the operator
    `X -> w X w`, `lambda = w^{1/2} S w^{1/2}`, and the block of the reduced
    (normal-equation) matrix is the Gram matrix of the scaled constraint
    matrices `w^{1/2} A_j w^{1/2}`.
  * `exponential`: the dual cone barrier
    `psi_d(z) = -log z3 - log(-z1 log(e z3 / (-z1)) + z2)` (degree 2; its
    negative gradient maps int K* to int K and back, which was verified
    numerically).  Gradient and Hessian are closed form; the 3x3 block is
    factored with an eigen-decomposition.
* Linear algebra: the Newton system is reduced (normal equations) onto the
  `x` variables plus the zero-cone rows, giving a dense
  `(n + #zero rows)` symmetric system that is solved with LAPACK through
  `numpy.linalg.solve`.  The cone contribution `A'(D+delta)^{-1}A` is
  assembled from sparse pieces: a row-weighted sparse Gram
  (`bincount` over the index pairs of the rows of A) for the diagonal parts,
  rank-one terms for the `soc` blocks, the 3-vectors per `exponential` block,
  and the dense scaled Gram for the `psd` blocks.  Everything is vectorised
  over cone blocks of equal size.
* Steps: Mehrotra's predictor-corrector with the adaptive
  `sigma = (mu_aff/mu)^3`, second-order correction, a fraction-to-boundary
  rule (tau = 0.995) with exact limit computation per cone (quadratic formula
  for `soc`, generalised eigenvalues for `psd`, bisection for the exponential
  cone), and separate primal/dual step lengths when P is empty.
* Termination uses exactly the acceptance quantities of the task
  (relative primal/dual residuals, normalised cone defects, absolute or
  relative duality gap), so the solver stops as soon as the independent
  checker's conditions are met with a safety margin, and the best iterate seen
  is returned if it satisfies them.
* If the iteration fails, the solve is retried from two other initial
  scalings before the infeasibility phase-1/dual-ray problems are solved.

## Linear algebra

Two backends are selected automatically from the size of the problem:

* **dense reduced (normal equations)** for `n + #zero rows <= 1200`: the cone
  contribution `A'(D+delta)^{-1}A` is assembled from sparse pieces (a
  row-weighted sparse Gram computed with `bincount` over the index pairs of
  the rows of A, rank-one terms for the `soc` blocks, three vectors per
  `exponential` block, the dense Gram of the scaled constraint matrices for
  `psd`), and the resulting symmetric system is solved with LAPACK.
* **sparse augmented KKT** otherwise (and whenever `psd` blocks are absent):
  `[[P+delta I, A'],[A, -(D+delta I)]]` is built as a scipy CSC matrix and
  factorised with SuperLU each iteration.  The `soc` blocks contribute
  `2uu' - (u'Ju)J` with `u = w^{-1}` and the `exponential` blocks their dense
  3x3 Hessian block.

## Infeasibility certificates

When the interior point iteration fails to converge, two auxiliary problems
are solved with the same code and their solutions are verified against the
exact acceptance formulas before being reported:

* `primal_infeasible`: the phase-1 problem
  `min t  s.t. Ax - t d + s = b, s in K, t >= 0` with `d` an interior
  direction of `K`.  A positive optimal `t` proves infeasibility and the
  multipliers of the `K` rows form the Farkas certificate `z in K*`,
  `A'z = 0`, `b'z < 0`.
* `dual_infeasible`: `min q'x  s.t. Px = 0, Ax + s = 0, s in K, ||x||_2 <= 1`.
  A negative optimum yields the descent ray `(x, s = -Ax)`.

## Limitations

Large `psd` blocks and `psd` problems whose reduced dimension exceeds ~1200
are not handled (the dense `psd` block cannot be represented sparsely), and
a few percent of instances stall just above the required tolerance.

## References

* S. Mehrotra, "On the implementation of a primal-dual interior point method",
  SIAM J. Optim. 2 (1992).
* Y. E. Nesterov and M. J. Todd, "Self-scaled barriers and interior-point
  methods for convex programming", Math. Oper. Res. 22 (1997).
* Y. E. Nesterov and A. S. Nemirovskii, "Interior Point Polynomial Algorithms
  in Convex Programming", SIAM (1994) - barriers for the exponential cone.
* P. Goulart and Y. Chen, "Clarabel: an interior-point solver for conic
  programs with quadratic objectives" (2024) - homogeneous embedding and
  Nesterov-Todd scaling of the psd cone.
* A. Domahidi, E. Chu, S. Boyd, "ECOS: an SOCP solver for embedded systems".
