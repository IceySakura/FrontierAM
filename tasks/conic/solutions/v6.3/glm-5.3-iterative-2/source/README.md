# Conic QP solver (candidate)

Solves

    minimize  (1/2) x'Px + q'x + c0
    subject to  Ax + s = b,  s in K

where K is a product of zero, nonnegative, second-order, positive
semidefinite and exponential cone blocks (the NPZ `cones` metadata).

## Usage

    ./build.sh                              # compile (gcc + libz.so.1)
    ./run.sh --input IN.npz --output OUT.npz

`run.sh` execs the compiled binary `conic`.  The binary reads the NPZ input
(`q, b, P_data/P_indices/P_indptr/P_shape, A_*` and `metadata_json`), solves
the problem and writes an NPZ result file containing `metadata_json`
(`{"schema_version":1,"status":...}`) plus the vectors required for that
status (`x,s,z` for `solved`, `z` for `primal_infeasible`, `x,s` for
`dual_infeasible`).  Everything is computed from the input file only; no
network, no precomputed answers, no cross-run state.  Total startup cost is
a few milliseconds (a single static C binary).

## Method

A primal-dual interior point method (Mehrotra predictor-corrector with a
second-order correction on the nonnegative blocks) applied to the KKT system
of the original problem,

    rd = Px + q + A'z,   rp = Ax + s - b,
    (s, z) in int(K) x int(K*),   <s,z> -> 0,

solved through the symmetric quasi-definite augmented system

    [ P        A'    ] [dx]   [ -rd        ]
    [ A   -(G^{-1})  ] [dz] = [ -rp - rho  ]

where `dz = -G ds + v` is the linearised complementarity condition and
`rho = G^{-1} v` is split as `mu * rhoA + rhoB`.  Per cone:

* **zero cone**: `s` is driven to zero; the block acts as an equality
  constraint with a free multiplier (only regularised in the factorisation).
* **nonnegative**: `G = diag(z/s)`, `rho = mu/z - s` (classical LP scaling).
* **second-order cone**: Nesterov-Todd scaling
  `w = Q(sqrt(s)) (Q(sqrt(s)) z)^{-1/2}`, `G^{-1} = Q(w)` (quadratic
  representation of the Jordan algebra).
* **PSD cone**: NT point `W = L (L'ZL)^{-1/2} L'` with `S = LL'`;
  `G^{-1}` is the congruence map `X -> W X W` written in the svec basis.
* **exponential cone**: generalised NT scaling
  `G = (H_{F*}(z))^{-1} # H_F(s)`, the matrix geometric mean of the primal
  barrier Hessian and the inverse dual barrier Hessian, using
  `F(u,v,w) = -log v - log(w - v exp(u/v))` and its dual
  `F*(a,b,c) = F(-b,-a,e c)`.

The augmented system is factorised by an up-looking sparse LDL^T
(elimination tree, symbolic row patterns via `ereach`, column counts) after a
greedy minimum-degree ordering that delays variables with a zero diagonal
(zero-cone rows, and columns with no `P` entry).  Static diagonal
regularisation plus iterative refinement against the unregularised matrix
gives accuracy; pivots are bumped when they collapse.  Steps are limited by
the exact cone boundary (spectral analysis for SOC/PSD, bisection for the
exponential cone) with a fraction-to-boundary rule.

Infeasibility: at every iteration the normalised iterates are tested against
the certificate conditions of the task (Farkas-type primal certificate from
`z`, descent direction from `x,s`); a matching certificate is reported as
`primal_infeasible` / `dual_infeasible`.

## Dependencies

gcc and the zlib runtime `libz.so.1` (present in the image) for reading
compressed NPZ inputs.  `zlib.h`/`zconf.h` in this directory are only used
at compile time.  No other libraries, no network.

## References

* S. Boyd, L. Vandenberghe, *Convex Optimization*, ch. 11.
* Y. Nesterov, M. Todd, "Primal-dual interior-point methods for self-scaled
  cones", SIAM J. Optim. 8(3), 1998.
* S. Mehrotra, "On the implementation of a primal-dual interior point
  method", SIAM J. Optim. 2(4), 1992.
* T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM 2006
  (up-looking sparse Cholesky/LDL^T, elimination trees, minimum degree).
* R. J. Vanderbei, "Symmetric quasi-definite matrices", SIAM J. Optim. 5(1),
  1995 (signed Cholesky factorisation of quasi-definite KKT systems).
* B. O'Donoghue, E. Chu, N. Parikh, S. Boyd, "Conic optimization via
  operator splitting and homogeneous self-dual embedding", J. Optim. Theory
  Appl. 169, 2016 (conic solver design, infeasibility certificates).

## Implementation notes / known limitations

* The sparse ordering is a greedy minimum degree with a work budget; when the
  budget is exceeded it falls back to a static minimum-degree order (single
  pass).  Fill-in, and therefore run time, is the main limitation on large
  sparse instances.
* Convergence is strongest on linear and quadratic (nonnegative/zero cone)
  instances; second-order, exponential and PSD instances often need more
  iterations than the budget allows and then return `unresolved`.
* The solver is a single static C binary: process start-up is ~1 ms, which
  matters because most evaluation instances have a one-second limit.
