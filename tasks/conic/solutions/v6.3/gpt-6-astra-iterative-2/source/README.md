# Offline Conic Solver

## Build And Run

```sh
./build.sh
./run.sh --input INPUT.npz --output OUTPUT.npz
```

The input and output paths may be anywhere permitted by the caller. The
working directory and CPU number are not hard-coded. All numerical libraries
use one thread and inherit the process's CPU affinity.

Dependencies are the preinstalled Python 3.12.14, NumPy 2.3.5, SciPy 1.16.3,
its bundled HiGHS 1.8.0, and GCC 12.2.0. `build.sh` compiles the C kernels and
prepares generic Python bytecode under this directory. No input instances
are read during building. There are no downloads, agent tools, services,
instance-dependent persistent state, or stored solutions.

## Method

The solver accepts all five cone families, quadratic objectives, arbitrary
cone-block order, and the specified isometric upper-triangular PSD encoding.
It checks candidate solutions and normalized infeasibility certificates in
the original coordinates before writing them. Objective values are omitted
from the output; the checker can compute them directly.

* LPs use a low-startup-cost NumPy/C path to HiGHS' array interface. Singleton
  rows become variable bounds. Both optimal points and certificates are
  checked, with a general-solver fallback.
* Separable diagonal bound QPs have a direct solution. Other QPs use either
  HiGHS with scaled active-set refinement or the local interior-point solver.
* The general solver uses a homogeneous primal-dual embedding, a Mehrotra
  predictor/corrector, Ruiz equilibration, and iterative linear refinement.
  QP correctors include the quadratic perspective's curvature.
* Nonnegative, Lorentz and PSD cones use symmetric primal-dual scaling.
  Exponential cones use an analytic logarithmically homogeneous dual barrier,
  analytic inverse Hessians, third-derivative corrections, centering steps,
  and a safeguarded secant-scaling alternative.
* Newton systems use reusable native sparse LDL, pivoted SuperLU, or
  equilibrated LAPACK symmetric-indefinite factorization according to
  structure and observed fill. Singleton bound rows are eliminated with
  multiplier recovery. PSD blocks use square-root-scaled Schur complements
  or sparse-entry Schur assembly.
* Fixed and affine-linked variables are eliminated using a weighted forest.
  Dual multipliers are reconstructed by leaf elimination. Original-space
  verification remains authoritative after every transformation.

All implementation source is included: Python orchestration and cone algebra,
plus `ldl.c` for sparse LDL, affine elimination/recovery, and CSC operations.
`CONIC_DEBUG=1` enables diagnostics on stderr.

## References And Validation

Development was offline; no external implementations or packages were
downloaded. The main algorithmic references are:

* Mehrotra (1992), implementation of primal-dual predictor/corrector methods.
* Nesterov and Todd (1997, 1998), self-scaled barriers and primal-dual scaling.
* Andersen, Roos and Terlaky (2003), homogeneous conic quadratic optimization.
* Skajaa and Ye (2015), homogeneous methods for nonsymmetric convex cones.
* Davis (2005), sparse elimination-tree LDL factorization.
* Huangfu and Hall (2018), the HiGHS dual revised simplex implementation.

Validation uses the supplied independent checker on the six interface
examples, five development inputs, and generated optimality, infeasibility,
degeneracy, scaling, and affine-recovery tests. Backend choices were compared
on interleaved runs; process-level timings include imports and NPZ I/O.
Asynchronous public evaluations are used to assess time-limit robustness.
All supplied cases also passed three fresh-process repeats after a source-only
rebuild, with the submission made read-only and a different working directory.
