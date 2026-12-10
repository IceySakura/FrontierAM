# Conic solver (candidate-v1)

A self-contained primal-dual interior-point solver for

    min  1/2 x'Px + q'x + c0      s.t.  Ax + s = b,  s in K,

with `K` a product of zero, nonnegative, second-order, exponential and PSD
cones.  Written in C99 with no external dependencies (only libm); the NPZ
reader, the deflate decoder, the sparse LDL' factorization and the minimum
degree ordering are all part of the submission.

## Running

    ./run.sh --input INPUT.npz --output OUTPUT.npz

`run.sh` execs `bin/conicsolver`.  `build.sh` rebuilds that binary from
`src/*.c` with `cc -O2` (about one second, no network access, no dependencies
beyond a C compiler and libm).  A prebuilt binary is shipped, so `build.sh`
only has to be run if the binary is missing.

## Files

| file | contents |
| --- | --- |
| `src/io.c` | zip/NPZ container reader with a self-contained `inflate` (RFC 1951), NPY parsing, JSON scanning of the metadata, NPZ result writer |
| `src/la.c` | dense symmetric eigen solver (Householder + implicit QL), quotient-graph minimum degree ordering, up-looking sparse LDL' with dynamic regularization |
| `src/cones.c` | Nesterov-Todd scaling, Newton-system operators, step lengths and cone violations for the five cone types |
| `src/solver.c` | equilibration, linear system assembly, the interior point iteration, the independent acceptance check, certificate extraction, driver |
| `src/main.c` | command line |

## Method

* **Formulation.**  Standard infeasible-start primal-dual path following on the
  KKT system, with a Mehrotra predictor-corrector.  The iteration stops only
  when an internal copy of the published acceptance test (the same residuals,
  cone defects and duality gap, computed on the original data) passes.
* **Scaling.**  Ruiz equilibration of `A` and `P` (row scaling constant inside
  each cone block so the cone structure is preserved) followed by a cost
  scaling of `q` and `P`; the solution is mapped back to the original
  coordinates before the check and before writing the result.
* **Linear system.**  Two equivalent forms are available and the solver picks
  between them automatically:
  * *hybrid normal equations* `[[P + A'H A, Aeq'],[Aeq, 0]]`, where the cone
    rows are eliminated analytically (cheap for sparse `A`, and the structured
    SOC/PSD scalings are applied as operators, never materialised as dense
    blocks of the factor);
  * *full KKT* `[[P, A'],[A, -H^{-1}]]` as a fallback when the first
    factorization shows a numerically singular pivot.
  Both are factorized by the same sparse LDL' with an approximate minimum
  degree ordering; equality rows (zero cone) are ordered after the variables
  they constrain so that their pivots are non-zero.  Each solve is followed by
  one or two steps of iterative refinement.
* **Cones.**
  * nonnegative: `H = diag(z/s)`.
  * second order: NT scaling built from the boost representation
    `W = rho^2 Lambda(theta, n)` obtained from `det(s)`, `det(z)` and the
    direction `z1 - rho^2 s1`; `H = W^2` is applied as a rank-one-plus-identity
    operator.
  * PSD: NT scaling from the geometric mean `G` with `G S G = Z`
    (`G = S^{-1/2}(S^{1/2}ZS^{1/2})^{1/2}S^{-1/2}`), `H(X) = G X G`; the dense
    matrix of the operator is formed once per iteration when the block is
    small enough, otherwise the operator form is used.
  * exponential: dual scaling `H = mu * hessian(barrier)(s)` with the standard
    barrier `-log(v log(w/v) - u) - log v - log w`; the right hand side uses
    the barrier gradient, so no Jordan structure is assumed.
  * zero: treated as equality rows, kept as a saddle-point block.
* **Infeasibility.**  Every iteration tests the current iterate (in original
  coordinates) against the published certificate conditions for
  `primal_infeasible` and `dual_infeasible` and returns the first one that
  verifies.

## Development notes

Developed and tested against the five public development instances and the
interface examples in `/workspace/samples`, using the bundled checker.  The
current build verifies 6 of the 6 interface examples and 2 of the 5
development instances; the remaining three (one SOC, one exponential, one PSD)
stall with very short steps and are returned as `unresolved`.

## References

* A. Domahidi, E. Chu, S. Boyd, *Efficient implementation of a scaled interior
  point algorithm for second-order cone programming*, ECC 2013 (ECOS).
* P. Goulart, Y. Chen, *Clarabel: An interior-point solver for conic programs
  with quadratic objectives*, 2024.
* L. Vandenberghe, *The CVXOPT linear and quadratic cone program solvers*
  (NT scaling for the nonnegative, second-order and PSD cones).
* T. Davis, *LDL: a sparse LDL' factorization package*.
* P. Amestoy, T. Davis, I. Duff, *An approximate minimum degree ordering
  algorithm*.
