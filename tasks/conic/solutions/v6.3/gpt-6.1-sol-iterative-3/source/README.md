# Offline Conic Solver

Run with `./run.sh --input INPUT.npz --output OUTPUT.npz`.
The input and result use schema version 1, CSC matrices, and the cone encodings
specified in the task. The entry point uses a single numerical thread and the
inherited CPU affinity. It requires no network, package installation, or agent
tools.

Run `./build.sh` once before solving. It prepares generic Python bytecode caches
inside the submission; it does not read any optimization instance.

Dependencies: Python 3.12.14, NumPy 2.3.5, SciPy 1.16.3, including its bundled
HiGHS 1.8.0 extension. All are preinstalled in the supplied numerical environment.

The solver uses HiGHS for linear and smaller quadratic programs, and a homogeneous
primal-dual interior-point method for larger quadratics and general conic programs. Symmetric cones
use Nesterov-Todd scaling; exponential cones use a logarithmically homogeneous
dual barrier. Results and infeasibility directions are checked in the original
coordinates against the specified residual, cone, and objective-gap conditions.

The implementation includes bound extraction, fixed-variable elimination,
constant-block and zero-coordinate cone-face reductions, analytic diagonal
quadratic solves, low-rank sparse expansions for large SOC blocks, batched
exponential barriers, iterative refinement, and active-constraint Newton
polishing. These transformations restore vectors to the original coordinates.
No input name, call order, or cross-instance numerical state is used.

Validation includes all six supplied interface examples and all five development
inputs, with independent checking; 100 generated primal-dual optimality cases
covering coefficient scales from 1e-6 to 1e6; generated primal and dual
infeasibility certificates for each nonlinear cone family; and SOC blocks with
10,000 rows and diagonal box-constrained quadratics with 100,000 variables.
The synthetic test generator is provided as `test_synthetic.py`. Local timings
are diagnostic, not a claim about the held-out evaluation. The latest completed
public feedback before final validation was 31.5/100, with 88/145 cases passed;
timeouts remain a limitation.

Main references:

* Nesterov and Todd, "Self-Scaled Barriers and Interior-Point Methods for Convex
  Programming", Mathematics of Operations Research, 1997.
* Andersen, Roos, and Terlaky, "On Implementing a Primal-Dual Interior-Point
  Method for Conic Quadratic Optimization", Mathematical Programming, 2003.
* Vandenberghe, "The CVXOPT Linear and Quadratic Cone Program Solvers", 2010.
* Goulart and Chen, "Clarabel: An Interior-Point Solver for Conic Programs with
  Quadratic Objectives", 2024.
* Huangfu and Hall, "Parallelizing the Dual Revised Simplex Method",
  Mathematical Programming Computation, 2018; HiGHS implementation.

No reference solver source or precomputed instance solutions are included.
