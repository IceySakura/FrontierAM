# Offline conic solver

The solver accepts schema-version-1 NPZ quadratic cone programs in CSC format.
It supports zero, nonnegative, second-order, exponential, and semidefinite
cones, including mixed products. From the submission directory:

```sh
./build.sh
./run.sh --input /absolute/problem.npz --output /absolute/result.npz
```

`build.sh` compiles the C++17 sources with GCC 12.2.0 for the portable-v1
Linux amd64 machine. The native code uses the installed libarchive 3.6.2
and the BLAS/LAPACK library supplied with SciPy 1.16.3. The fallback uses
Python 3.12.14, NumPy 2.3.5, and SciPy 1.16.3, including its SuperLU and
HiGHS 1.8.0 backends. There is no package installation or network access.
Numerical computations use one thread and inherit the process affinity.

## Methods

- The general path uses a homogeneous quadratic embedding with Ruiz
  equilibration and a primal-dual predictor-corrector. It uses Nesterov-Todd
  scaling on symmetric cones and primal-dual barrier scaling on exponential
  cones. It can recover either infeasibility certificate directly.
- The native Newton systems reuse symbolic sparse LDL analysis. Dense
  trailing blocks use LAPACK, and a pivoted sparse backend is available as
  a fallback. Regularization, iterative refinement, and active-face
  polishing improve the solution accuracy.
- Presolve handles simple bounds, sparse affine equalities, and low-rank
  Hessians. LPs can use HiGHS' interior-point or simplex backends and a
  bounded network-flow fallback. Diagonal, box, and equality-constrained
  QPs have specialized paths; an operator-splitting fallback can also
  estimate the active inequalities.
- The semidefinite path uses svec congruences and Schur elimination, with
  a matrix-free fallback when the explicit Schur matrix is too large.
  It can split disconnected matrix blocks, convert order-two blocks to
  SOCs, and reduce structurally zero-diagonal faces.

Candidates are checked in original coordinates: the linear residuals,
cone defects, and objective gap for `solved`, or the normalized margin and
cone and linear defects for an infeasibility certificate. The program
returns `unresolved` if no candidate passes. It does not report optional
objective values.

## Validation

All six bundled interface examples and all five bundled development instances
passed the independent checker in three fresh processes each. Additional
generated checks included empty and unconstrained models, both infeasibility
directions, a PSD face with a structurally zero diagonal, and low-rank and
equality-constrained QPs. A source-only build was also tested with the build
directory made read-only during solution. The best public development run
passed 124 of 145 cases (69.1/100 on the public score scale). This is feedback
from one run per public case, not a held-out result.

## References

- Mehrotra, *On the implementation of a primal-dual interior point method*.
- Nesterov and Todd, *Self-scaled barriers and interior-point methods for
  convex programming*.
- Goulart and Chen, *Clarabel: An interior-point solver for conic programs
  with quadratic objectives*.
- Dahl and Andersen, *A primal-dual interior-point algorithm for
  nonsymmetric exponential-cone optimization*.
- Goldberg and Tarjan, *Finding minimum-cost circulations by successive
  approximation*.
- Stellato et al., *OSQP: an operator splitting solver for quadratic
  programs*. HiGHS, LAPACK, and SuperLU are installed backend implementations.
